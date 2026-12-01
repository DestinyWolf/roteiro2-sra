#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Orquestrador modular de navegação autônoma com EKF (TEC220 - Roteiro 3).

Integra:
  1. Planejamento de caminhos (Minkowski + Grid + Brushfire + Campo de Potencial + A*)
     reutilizando `gerar_trajetoria.py` e `limites_mesa.py`.
  2. Leitura não-bloqueante da câmera fixa superior (`CameraTracker`), reutilizando
     `calibracao_camera.npz`, `calibracao_mesa.json` e `gerar_mapa.py`.
  3. Filtro de Kalman Estendido (`EKFTracker`) sobre `kalman_filter.py`, com:
     - Conversão de pacotes `<O,x,y,th,v,w,t_ms>` em `(delta_s, delta_theta)` com sinal;
     - Rastreamento paralelo de odometria pura (dead-reckoning) para comparação;
     - Ressincronização limpa após `<Z,x,y,th>` (sem saltos falsos);
     - Proteção contra outliers da câmera via gating de distância de Mahalanobis;
     - Recuperação automática de "robô sequestrado" (N inovações altas consistentes).
  4. Controle de alto nível via RF (`pose_estimation.py`), pulando a Fase 2 nos
     waypoints intermediários (`th_deg = None`) e fechando a malha por EKF + câmera.
  5. Logs (CSV + JSON) e gráficos PNG (matplotlib com fallback OpenCV) em `logs/`.

Modos disponíveis (`--modo`):
  - `navegar` (padrão): planejamento completo a partir de `mapa_obstaculos.json`
    + execução waypoint a waypoint em malha fechada com EKF.
  - `waypoint-unico`: envia um único waypoint (`--alvo X Y [--alvo-theta TH]`),
    compara Odometria Pura vs. Câmera vs. EKF (e opcionalmente corrige fisicamente).
  - `trajetoria-fixa`: executa trajetórias de teste (`--tipo reta|curva` ou
    `--waypoints-csv arquivo.csv`) para os Experimentos 2 e 3.
  - `validar-ekf`: valida convergência de `sigma` e recuperação de "robô sequestrado"
    sem acionar os motores (Experimento 1).
"""

import argparse
import csv
import datetime
import json
import math
import os
import queue
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import gerar_mapa as gm
import gerar_trajetoria as gt
import kalman_filter as kf
import limites_mesa
import pose_estimation as ps


AQUI = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 1. CONFIGURAÇÕES E UTILITÁRIOS
# ==============================================================================
def rad_para_deg_norm(ang_rad: float) -> float:
    """Converte radianos para graus normalizados em [-180, 180)."""
    return float(np.rad2deg(kf.norm_angle(ang_rad)))


def deg_para_rad_norm(ang_deg: float) -> float:
    """Converte graus para radianos normalizados em [-pi, pi)."""
    return float(kf.norm_angle(np.deg2rad(ang_deg)))


@dataclass
class EKFConfig:
    """Parâmetros do Filtro de Kalman Estendido e proteções."""
    # Incerteza inicial [m, m, rad]
    sigma0_xy_m: float = 0.05
    sigma0_th_deg: float = 8.0

    # Ruído de processo proporcional ao movimento (para pacotes a ~100 Hz)
    # Var(x,y) cresce proporcionalmente a |delta_s|; Var(theta) a |delta_theta| e |delta_s|
    k_xy_por_sqrt_m: float = 0.07          # ~7 cm de desvio padrão acumulado em 1 m
    k_th_por_sqrt_rad: float = 0.16        # ~0.16 rad por sqrt(rad) girado
    k_th_por_sqrt_m: float = math.radians(12.0)  # deriva angular ao andar reto
    r_piso_mov_xy: float = 1e-4            # piso por passo quando há movimento [m]
    r_piso_mov_th: float = math.radians(0.05)  # piso angular quando há movimento [rad]
    r_estacionario_xy: float = 0.0         # ruído por passo quando parado [m]
    r_estacionario_th: float = 0.0         # ruído angular quando parado [rad]

    # Ruído da câmera fixa superior [m, m, rad]
    sigma_cam_xy_m: float = 0.015
    sigma_cam_th_deg: float = 4.0

    # Proteção contra outliers e "robô sequestrado"
    usar_gating: bool = True
    mahalanobis_limiar: float = 4.5
    sequestro_consecutivos: int = 3
    sequestro_consistencia_m: float = 0.12
    sequestro_consistencia_deg: float = 35.0
    sequestro_inflar_xy_m: float = 0.50
    sequestro_inflar_th_deg: float = 90.0

    # Limite físico de salto em um único pacote de odometria (evita saltos falsos)
    max_delta_s_pacote_m: float = 0.25
    max_delta_th_pacote_deg: float = 60.0

    def matriz_Q(self) -> np.ndarray:
        sxy = self.sigma_cam_xy_m
        sth = math.radians(self.sigma_cam_th_deg)
        return np.diag([sxy ** 2, sxy ** 2, sth ** 2]).astype(float)

    def matriz_sigma0(self) -> np.ndarray:
        sxy = self.sigma0_xy_m
        sth = math.radians(self.sigma0_th_deg)
        return np.diag([sxy ** 2, sxy ** 2, sth ** 2]).astype(float)

    def matriz_R(self, delta_s: float, delta_theta: float) -> np.ndarray:
        ads = abs(float(delta_s))
        adth = abs(float(delta_theta))
        if ads < 1e-7 and adth < 1e-7:
            return np.diag([
                self.r_estacionario_xy ** 2,
                self.r_estacionario_xy ** 2,
                self.r_estacionario_th ** 2,
            ]).astype(float)
        var_xy = (self.k_xy_por_sqrt_m ** 2) * ads + self.r_piso_mov_xy ** 2
        var_th = (
            (self.k_th_por_sqrt_rad ** 2) * adth
            + (self.k_th_por_sqrt_m ** 2) * ads
            + self.r_piso_mov_th ** 2
        )
        return np.diag([var_xy, var_xy, var_th]).astype(float)


@dataclass
class NavConfig:
    """Parâmetros gerais de navegação e execução."""
    tol_m: float = 0.05
    tol_th_deg: float = 8.0
    max_tentativas_wp: int = 3
    tempo_estabilizacao_s: float = 0.25
    timeout_wp_s: float = 60.0
    cam_tentativas: int = 3
    cam_intervalo_s: float = 0.05
    inverter_y_robo: bool = False
    y_max_mesa_m: float = 1.21
    fator_odometria: float = 1.0
    comp_angular_graus: float = 0.0
    sincronizar_z_apos_correcao: bool = True
    verbose: bool = True


# ==============================================================================
# 2. RASTREADOR DE CÂMERA NÃO-BLOQUEANTE (CameraTracker)
# ==============================================================================
class CameraTracker:
    """Leitura contínua e não-bloqueante da pose do robô pela câmera superior.

    Mantém o `cv2.VideoCapture` aberto, descarta frames antigos do buffer,
    corrige distorção via `gerar_mapa.corrigir_distorcao()` (`calibracao_camera.npz`),
    carrega a homografia da mesa via `gerar_mapa.carregar_calibracao()`
    (`calibracao_mesa.json`), adapta `cantos_calibrados` e `contorno_mesa_px` caso
    a resolução do frame difira da calibrada (ex.: 1280x720), retifica a mesa
    e detecta `(x_m, y_m, theta_graus)` via `gerar_mapa.detectar_robo_hsv()`.
    """

    def __init__(
        self,
        camera: Any = 0,
        calib_mesa_path: str = "calibracao_mesa.json",
        cam_calib_path: str = "calibracao_camera.npz",
        usar_undistort: bool = True,
        descartar_frames: int = 5,
        offset_theta_graus: float = 0.0,
        offset_centro_m: float = 0.075,
        limiar_corpo_v: int = 90,
        abrir_ao_iniciar: bool = True,
    ):
        self.camera = camera
        self.calib_mesa_path = self._resolver_caminho(calib_mesa_path)
        self.cam_calib_path = self._resolver_caminho(cam_calib_path)
        self.usar_undistort = usar_undistort
        self.descartar_frames = max(0, int(descartar_frames))

        self.cfg_base = gm.ConfigMapa(
            offset_theta_robo_graus=offset_theta_graus,
            offset_centro_robo_m=offset_centro_m,
            limiar_corpo_robo_v=limiar_corpo_v,
            sem_gui=True,
        )
        if not gm.carregar_calibracao(self.calib_mesa_path, self.cfg_base):
            raise FileNotFoundError(
                f"Arquivo de calibração da mesa não encontrado: {self.calib_mesa_path}"
            )
        if self.cfg_base.cantos_calibrados is None:
            raise ValueError(
                f"Calibração '{self.calib_mesa_path}' não contém 'cantos_img_px'."
            )

        self._cap: Optional[cv2.VideoCapture] = None
        # Cache por resolução (larg_img, alt_img) -> (cfg_frame, cantos_f32, mascara_mesa)
        self._cache_geom: Dict[Tuple[int, int], Tuple[gm.ConfigMapa, np.ndarray, Optional[np.ndarray]]] = {}
        self.ultimo_dados_robo: Optional[Dict[str, Any]] = None
        self.ultima_mesa_retificada: Optional[np.ndarray] = None

        if abrir_ao_iniciar:
            self.abrir()

    @staticmethod
    def _resolver_caminho(caminho: str) -> str:
        if os.path.isabs(caminho) or os.path.exists(caminho):
            return caminho
        candidato = os.path.join(AQUI, caminho)
        return candidato if os.path.exists(candidato) else caminho

    def abrir(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            return
        indice = gm.resolver_camera(self.camera)
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if sys.platform.startswith("linux") else [
            cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY
        ]
        for backend in backends:
            cap = cv2.VideoCapture(indice, backend)
            if cap.isOpened():
                # Tenta solicitar a resolução da calibração (1280x720)
                if self.cfg_base.largura_camera_px > 0 and self.cfg_base.altura_camera_px > 0:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg_base.largura_camera_px))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg_base.altura_camera_px))
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                for _ in range(25):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        self._cap = cap
                        return
                    time.sleep(0.05)
            cap.release()
        raise RuntimeError(
            f"Não foi possível abrir a câmera '{self.camera}' (índice {indice}) em modo não-bloqueante."
        )

    def fechar(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def __enter__(self) -> "CameraTracker":
        self.abrir()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.fechar()

    def _preparar_geometria(
        self, larg_img: int, alt_img: int
    ) -> Tuple[gm.ConfigMapa, np.ndarray, Optional[np.ndarray]]:
        chave = (larg_img, alt_img)
        if chave in self._cache_geom:
            return self._cache_geom[chave]

        cfg_frame = gm.ConfigMapa(**self.cfg_base.__dict__)
        cantos = np.array(cfg_frame.cantos_calibrados, dtype=np.float32)

        w_cal = cfg_frame.largura_camera_px
        h_cal = cfg_frame.altura_camera_px
        sx = (larg_img / float(w_cal)) if (w_cal > 0 and larg_img != w_cal) else 1.0
        sy = (alt_img / float(h_cal)) if (h_cal > 0 and alt_img != h_cal) else 1.0

        if sx != 1.0 or sy != 1.0:
            cantos[:, 0] *= sx
            cantos[:, 1] *= sy

        escala = gm.calcular_escala_cantos_px(
            cantos, cfg_frame.largura_mesa_m, cfg_frame.altura_mesa_m
        )
        cfg_frame.pixels_por_metro = escala["pixels_por_metro"]
        cfg_frame.metros_por_pixel = escala["metros_por_pixel"]

        mascara_mesa = None
        if cfg_frame.contorno_mesa_px is not None:
            contorno = np.array(cfg_frame.contorno_mesa_px, dtype=np.float32)
            if sx != 1.0 or sy != 1.0:
                contorno[:, 0] *= sx
                contorno[:, 1] *= sy
            H = gm.matriz_retificacao(cantos, cfg_frame)
            contorno_ret = gm.aplicar_homografia(contorno, H)
            w_ret, h_ret = gm.dimensoes_retificada_px(cfg_frame)
            mascara_mesa = np.zeros((h_ret, w_ret), dtype=np.uint8)
            cv2.fillPoly(mascara_mesa, [np.round(contorno_ret).astype(np.int32)], 255)

        self._cache_geom[chave] = (cfg_frame, cantos, mascara_mesa)
        return cfg_frame, cantos, mascara_mesa

    def ler_pose_de_frame(self, frame: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """Processa um frame BGR já capturado e retorna `(x_m, y_m, theta_graus)` ou `None`."""
        if frame is None or frame.size == 0:
            return None

        img = frame
        if self.usar_undistort and os.path.exists(self.cam_calib_path):
            img = gm.corrigir_distorcao(img, self.cam_calib_path)

        alt_img, larg_img = img.shape[:2]
        cfg_frame, cantos, mascara_mesa = self._preparar_geometria(larg_img, alt_img)

        mesa_ret = gm.retificar_mesa(img, cantos, cfg_frame)
        self.ultima_mesa_retificada = mesa_ret

        dados_robo, _ = gm.detectar_robo_hsv(mesa_ret, cfg_frame, mascara_mesa)
        self.ultimo_dados_robo = dados_robo
        if dados_robo is None:
            return None

        return (
            float(dados_robo["x_m"]),
            float(dados_robo["y_m"]),
            float(dados_robo["theta_graus"]),
        )

    def ler_pose(self, descartar_frames: Optional[int] = None) -> Optional[Tuple[float, float, float]]:
        """Descarta frames antigos do buffer, captura o frame atual e retorna `(x_m, y_m, theta_graus)` ou `None`."""
        if self._cap is None or not self._cap.isOpened():
            self.abrir()

        n_drop = self.descartar_frames if descartar_frames is None else max(0, int(descartar_frames))
        for _ in range(n_drop):
            self._cap.grab()

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return self.ler_pose_de_frame(frame)


# ==============================================================================
# 3. RASTREADOR EKF COM ODOMETRIA PARALELA, GATING E SEQUESTRO (EKFTracker)
# ==============================================================================
@dataclass
class ResultadoCorrecao:
    aceita: bool
    evento: str  # "corr", "dropout", "outlier", "sequestro_recuperado"
    d_mahal: Optional[float]
    pose_cam: Optional[Tuple[float, float, float]]
    mu_antes: np.ndarray
    mu_depois: np.ndarray
    sigma_diag_sqrt: np.ndarray


class EKFTracker:
    """Gerencia o estado do EKF, conversão `<O,...>` -> `(delta_s, delta_theta)`,
    odometria pura em paralelo, ressincronização `<Z>` e proteção contra outliers/sequestro.
    """

    def __init__(self, x0: float, y0: float, theta0_deg: float, cfg: Optional[EKFConfig] = None):
        self.cfg = cfg or EKFConfig()
        th0_rad = deg_para_rad_norm(theta0_deg)
        self.mu = np.array([float(x0), float(y0), th0_rad], dtype=float)
        self.sigma = self.cfg.matriz_sigma0()
        self.Q = self.cfg.matriz_Q()

        # Odometria pura (dead-reckoning contínuo, nunca resetado por <Z>)
        self.odo_pura = self.mu.copy()

        # Última odometria bruta recebida do robô (no referencial da mesa)
        self._ref_odom: Optional[Tuple[float, float, float]] = (float(x0), float(y0), th0_rad)

        # Histórico para detecção de "robô sequestrado"
        self._rejeicoes_consecutivas: List[np.ndarray] = []

        # Estatísticas acumuladas
        self.n_predicoes = 0
        self.n_correcoes = 0
        self.n_dropouts = 0
        self.n_outliers = 0
        self.n_sequestros = 0
        self.n_saltos_descartados = 0

    def pose_ekf_deg(self) -> Tuple[float, float, float]:
        return float(self.mu[0]), float(self.mu[1]), rad_para_deg_norm(self.mu[2])

    def pose_odo_pura_deg(self) -> Tuple[float, float, float]:
        return float(self.odo_pura[0]), float(self.odo_pura[1]), rad_para_deg_norm(self.odo_pura[2])

    def sigma_desvio_padrao(self) -> Tuple[float, float, float]:
        dp = np.sqrt(np.maximum(np.diag(self.sigma), 0.0))
        return float(dp[0]), float(dp[1]), float(np.rad2deg(dp[2]))

    def ressincronizar_odometria(
        self,
        x_m: Optional[float] = None,
        y_m: Optional[float] = None,
        theta_deg: Optional[float] = None,
    ) -> None:
        """Ressincroniza a referência de odometria bruta após um comando `<Z,x,y,th>`.

        Se coordenadas forem passadas, define a nova referência exatamente nessa pose.
        Se omitidas (`None`), o próximo pacote `<O,...>` estabelecerá a nova base com delta=0.
        """
        if x_m is None or y_m is None or theta_deg is None:
            self._ref_odom = None
        else:
            self._ref_odom = (float(x_m), float(y_m), deg_para_rad_norm(theta_deg))

    def processar_odometria(
        self, x_m: float, y_m: float, theta_deg: float
    ) -> Tuple[float, float, bool]:
        """Converte uma leitura `<O,x,y,th,...>` (já no referencial da mesa) em
        `(delta_s, delta_theta)` e aplica `ekf_pred` + atualização da odometria pura.

        Retorna `(delta_s, delta_theta, aplicado)`.
        """
        th_rad = deg_para_rad_norm(theta_deg)
        if self._ref_odom is None:
            self._ref_odom = (float(x_m), float(y_m), th_rad)
            return 0.0, 0.0, False

        x_prev, y_prev, th_prev = self._ref_odom
        dx = float(x_m) - x_prev
        dy = float(y_m) - y_prev
        delta_theta = float(kf.norm_angle(th_rad - th_prev))

        # Projeção no eixo frontal médio preserva o sinal (avanço > 0, ré < 0)
        th_meio = float(kf.norm_angle(th_prev + 0.5 * delta_theta))
        proj = dx * math.cos(th_meio) + dy * math.sin(th_meio)
        dist = math.hypot(dx, dy)
        # Se movimento quase puramente longitudinal, proj == ±dist; usa proj para
        # preservar sinal e evitar amplificar jitter lateral de quantização.
        delta_s = float(proj)

        # Proteção contra saltos espúrios (ex.: pacote antigo em trânsito após <Z>)
        if (
            dist > self.cfg.max_delta_s_pacote_m
            or abs(delta_theta) > math.radians(self.cfg.max_delta_th_pacote_deg)
        ):
            self.n_saltos_descartados += 1
            self._ref_odom = (float(x_m), float(y_m), th_rad)
            return 0.0, 0.0, False

        self._ref_odom = (float(x_m), float(y_m), th_rad)
        self.predizer(delta_s, delta_theta)
        return delta_s, delta_theta, True

    def predizer(self, delta_s: float, delta_theta: float) -> Tuple[np.ndarray, np.ndarray]:
        """Executa passo de predição no EKF e integra a odometria pura em paralelo."""
        R = self.cfg.matriz_R(delta_s, delta_theta)
        self.mu, self.sigma = kf.ekf_pred(self.mu, self.sigma, delta_s, delta_theta, R)
        self.odo_pura, _ = kf.ekf_pred(
            self.odo_pura, np.zeros((3, 3), dtype=float), delta_s, delta_theta, np.zeros((3, 3))
        )
        self.n_predicoes += 1
        return self.mu.copy(), self.sigma.copy()

    def _rejeicoes_sao_consistentes(self) -> bool:
        """Verifica se as últimas N medições rejeitadas concordam entre si (robô sequestrado)."""
        n = self.cfg.sequestro_consecutivos
        if len(self._rejeicoes_consecutivas) < n:
            return False
        janela = self._rejeicoes_consecutivas[-n:]
        ref = janela[-1]
        for z in janela[:-1]:
            dist_xy = float(np.linalg.norm(z[:2] - ref[:2]))
            dist_th = abs(float(kf.norm_angle(z[2] - ref[2])))
            if (
                dist_xy > self.cfg.sequestro_consistencia_m
                or dist_th > math.radians(self.cfg.sequestro_consistencia_deg)
            ):
                return False
        return True

    def corrigir_camera(
        self, pose_cam: Optional[Tuple[float, float, float]]
    ) -> ResultadoCorrecao:
        """Aplica `ekf_corr` com gating de Mahalanobis e recuperação de robô sequestrado."""
        mu_antes = self.mu.copy()

        if pose_cam is None or any(v is None for v in pose_cam):
            self.n_dropouts += 1
            return ResultadoCorrecao(
                aceita=False,
                evento="dropout",
                d_mahal=None,
                pose_cam=None,
                mu_antes=mu_antes,
                mu_depois=self.mu.copy(),
                sigma_diag_sqrt=np.sqrt(np.maximum(np.diag(self.sigma), 0.0)),
            )

        x_cam, y_cam, th_cam_deg = float(pose_cam[0]), float(pose_cam[1]), float(pose_cam[2])
        d_mahal, _, _ = kf.distancia_mahalanobis(
            self.mu, self.sigma, x_cam, y_cam, th_cam_deg, self.Q
        )

        if self.cfg.usar_gating and d_mahal > self.cfg.mahalanobis_limiar:
            z_vec = np.array([x_cam, y_cam, deg_para_rad_norm(th_cam_deg)], dtype=float)
            self._rejeicoes_consecutivas.append(z_vec)

            if self._rejeicoes_sao_consistentes():
                # Recuperação de "robô sequestrado": infla sigma e realinha pela câmera
                sxy = self.cfg.sequestro_inflar_xy_m
                sth = math.radians(self.cfg.sequestro_inflar_th_deg)
                sigma_inflada = np.diag([sxy ** 2, sxy ** 2, sth ** 2]).astype(float)
                self.mu, self.sigma = kf.ekf_corr(
                    self.mu, sigma_inflada, x_cam, y_cam, th_cam_deg, self.Q
                )
                # Faz um segundo passe a partir da média do cluster se ainda restar grande resíduo
                res_pos = math.hypot(self.mu[0] - x_cam, self.mu[1] - y_cam)
                if res_pos > 3.0 * self.cfg.sigma_cam_xy_m:
                    self.mu = z_vec.copy()
                    self.sigma = self.Q.copy()

                self._rejeicoes_consecutivas.clear()
                self.n_sequestros += 1
                self.n_correcoes += 1
                return ResultadoCorrecao(
                    aceita=True,
                    evento="sequestro_recuperado",
                    d_mahal=d_mahal,
                    pose_cam=(x_cam, y_cam, th_cam_deg),
                    mu_antes=mu_antes,
                    mu_depois=self.mu.copy(),
                    sigma_diag_sqrt=np.sqrt(np.maximum(np.diag(self.sigma), 0.0)),
                )

            # Outlier isolado ou leituras incoerentes -> rejeita
            self.n_outliers += 1
            return ResultadoCorrecao(
                aceita=False,
                evento="outlier",
                d_mahal=d_mahal,
                pose_cam=(x_cam, y_cam, th_cam_deg),
                mu_antes=mu_antes,
                mu_depois=self.mu.copy(),
                sigma_diag_sqrt=np.sqrt(np.maximum(np.diag(self.sigma), 0.0)),
            )

        # Medição aceita normalmente
        self._rejeicoes_consecutivas.clear()
        self.mu, self.sigma = kf.ekf_corr(self.mu, self.sigma, x_cam, y_cam, th_cam_deg, self.Q)
        self.n_correcoes += 1
        return ResultadoCorrecao(
            aceita=True,
            evento="corr",
            d_mahal=d_mahal,
            pose_cam=(x_cam, y_cam, th_cam_deg),
            mu_antes=mu_antes,
            mu_depois=self.mu.copy(),
            sigma_diag_sqrt=np.sqrt(np.maximum(np.diag(self.sigma), 0.0)),
        )


# ==============================================================================
# 4. INTERFACE RF + LOOP DE CONTROLE COM EKF
# ==============================================================================
class RFRobotLink:
    """Encapsula a comunicação RF (`pose_estimation.py`) com suporte a mocks em testes."""

    def __init__(
        self,
        ser: Any,
        rx_q: "queue.Queue[str]",
        running: Optional[Dict[str, bool]] = None,
        rx_thread: Optional[Any] = None,
        close_fn: Optional[Callable[[], None]] = None,
        inverter_y: bool = False,
        y_max_m: float = 1.21,
    ):
        self.ser = ser
        self.rx_q = rx_q
        self.running = running
        self.rx_thread = rx_thread
        self._close_fn = close_fn
        self.inverter_y = inverter_y
        self.y_max_m = float(y_max_m)
        self._fechado = False

    @classmethod
    def conectar(
        cls,
        port: str,
        baud: int = ps.DEFAULT_BAUD,
        timeout: float = ps.DEFAULT_TMO,
        inverter_y: bool = False,
        y_max_m: float = 1.21,
    ) -> "RFRobotLink":
        ser, rx_q, running, t = ps.connect(port=port, baud=baud, timeout=timeout)
        return cls(
            ser=ser,
            rx_q=rx_q,
            running=running,
            rx_thread=t,
            inverter_y=inverter_y,
            y_max_m=y_max_m,
        )

    def mesa_para_robo(
        self, x: float, y: float, th_deg: Optional[float]
    ) -> Tuple[float, float, Optional[float]]:
        if not self.inverter_y:
            return float(x), float(y), (None if th_deg is None else float(th_deg))
        return (
            float(x),
            self.y_max_m - float(y),
            None if th_deg is None else -float(th_deg),
        )

    def robo_para_mesa(self, odom: ps.Odom) -> ps.Odom:
        if not self.inverter_y:
            return odom
        return ps.Odom(
            x=odom.x,
            y=self.y_max_m - odom.y,
            th_deg=-odom.th_deg,
            v=odom.v,
            w=-odom.w,
            t_ms=odom.t_ms,
        )

    def handshake(self, retries: int = 10, per_try: float = 0.3) -> bool:
        return ps.handshake(self.ser, self.rx_q, retries=retries, per_try=per_try)

    def send_v(self, v_lin: float, v_ang: float) -> None:
        w_cmd = -v_ang if self.inverter_y else v_ang
        ps.send_v(self.ser, v_lin, w_cmd)

    def stop(self) -> Optional[str]:
        self.send_v(0.0, 0.0)
        return ps.stop(self.ser, self.rx_q)

    def drain_odom(self) -> List[ps.Odom]:
        """Lê TODOS os pacotes `<O,...>` pendentes em ordem (no referencial da mesa)."""
        pacotes: List[ps.Odom] = []
        while True:
            try:
                line = self.rx_q.get_nowait()
            except queue.Empty:
                break
            m = ps.RX_ODOM_RE.match(line)
            if m:
                x, y, th, v, w, t_ms = m.groups()
                odom = ps.Odom(float(x), float(y), float(th), float(v), float(w), int(t_ms))
                pacotes.append(self.robo_para_mesa(odom))
        return pacotes

    def set_pose_e_sincronizar(
        self,
        tracker: EKFTracker,
        x_m: float,
        y_m: float,
        th_deg: float,
        aguardar_confirmacao_s: float = 0.25,
    ) -> Optional[str]:
        """Envia `<Z,x,y,th>`, descarta pacotes antigos e ressincroniza `EKFTracker` sem saltos falsos."""
        # Limpa pacotes antigos antes de enviar <Z>
        ps.drain_odom(self.rx_q)
        xr, yr, thr = self.mesa_para_robo(x_m, y_m, th_deg)
        resp = ps.set_pose(self.ser, self.rx_q, xr, yr, thr)

        # Aguarda o primeiro <O,...> pós-<Z> próximo à pose redefinida, ignorando pacotes stale
        confirmado = False
        ultimo_valido: Optional[ps.Odom] = None
        deadline = time.monotonic() + max(0.0, aguardar_confirmacao_s)
        while True:
            pacotes = self.drain_odom()
            for o in pacotes:
                dist = math.hypot(o.x - x_m, o.y - y_m)
                dth = abs(kf.norm_angle(math.radians(o.th_deg - th_deg)))
                if dist <= 0.05 and dth <= math.radians(10.0):
                    ultimo_valido = o
                    confirmado = True
            if confirmado or time.monotonic() >= deadline:
                break
            time.sleep(0.005)

        if confirmado and ultimo_valido is not None:
            tracker.ressincronizar_odometria(ultimo_valido.x, ultimo_valido.y, ultimo_valido.th_deg)
            # Recoloca o pacote confirmado na fila para que o próximo controlador inicie sem atraso
            xr_v, yr_v, thr_v = self.mesa_para_robo(ultimo_valido.x, ultimo_valido.y, ultimo_valido.th_deg)
            self.rx_q.put(
                f"<O,{xr_v:.4f},{yr_v:.4f},{thr_v:.2f},{ultimo_valido.v:.4f},{ultimo_valido.w:.4f},{ultimo_valido.t_ms}>"
            )
        else:
            tracker.ressincronizar_odometria(x_m, y_m, th_deg)
        return resp

    def fechar_com_seguranca(self) -> None:
        if self._fechado:
            return
        self._fechado = True
        try:
            self.send_v(0.0, 0.0)
        except Exception:
            pass
        try:
            ps.stop(self.ser, self.rx_q)
        except Exception:
            pass
        if self._close_fn is not None:
            try:
                self._close_fn()
            except Exception:
                pass
        elif self.running is not None and self.rx_thread is not None:
            ps.close(self.ser, self.running, self.rx_thread)
        else:
            try:
                self.ser.close()
            except Exception:
                pass


# ==============================================================================
# 5. REGISTRO DE LOGS (CSV + JSON) E GERAÇÃO DE GRÁFICOS (matplotlib / OpenCV)
# ==============================================================================
class ExperimentLogger:
    """Coleta histórico de poses/erros/covariância e exporta CSV, JSON e PNG."""

    CAMPOS_CSV = [
        "t_s", "modo", "wp_idx", "tentativa", "evento",
        "odo_x", "odo_y", "odo_th_deg",
        "cam_x", "cam_y", "cam_th_deg",
        "ekf_x", "ekf_y", "ekf_th_deg",
        "sigma_x", "sigma_y", "sigma_th_deg",
        "d_mahal",
        "erro_pos_odo_m", "erro_th_odo_deg",
        "erro_pos_ekf_m", "erro_th_ekf_deg",
        "alvo_x", "alvo_y",
    ]

    def __init__(self, modo: str, log_dir: str = "logs", prefixo: Optional[str] = None):
        self.modo = modo
        self.log_dir = log_dir if os.path.isabs(log_dir) else os.path.join(AQUI, log_dir)
        os.makedirs(self.log_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.prefixo = prefixo or f"{modo}_{ts}"
        self.t0 = time.monotonic()
        self.registros: List[Dict[str, Any]] = []

    def registrar(
        self,
        tracker: EKFTracker,
        evento: str,
        wp_idx: int = -1,
        tentativa: int = 0,
        pose_cam: Optional[Tuple[float, float, float]] = None,
        d_mahal: Optional[float] = None,
        alvo_xy: Optional[Tuple[float, float]] = None,
        t_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        ox, oy, oth = tracker.pose_odo_pura_deg()
        ex, ey, eth = tracker.pose_ekf_deg()
        sx, sy, sth = tracker.sigma_desvio_padrao()

        cx = cy = cth = None
        err_p_odo = err_th_odo = err_p_ekf = err_th_ekf = None
        if pose_cam is not None and all(v is not None for v in pose_cam):
            cx, cy, cth = float(pose_cam[0]), float(pose_cam[1]), float(pose_cam[2])
            err_p_odo = math.hypot(ox - cx, oy - cy)
            err_th_odo = abs(rad_para_deg_norm(math.radians(oth - cth)))
            err_p_ekf = math.hypot(ex - cx, ey - cy)
            err_th_ekf = abs(rad_para_deg_norm(math.radians(eth - cth)))

        reg = {
            "t_s": round(time.monotonic() - self.t0 if t_s is None else float(t_s), 4),
            "modo": self.modo,
            "wp_idx": int(wp_idx),
            "tentativa": int(tentativa),
            "evento": evento,
            "odo_x": round(ox, 5),
            "odo_y": round(oy, 5),
            "odo_th_deg": round(oth, 3),
            "cam_x": None if cx is None else round(cx, 5),
            "cam_y": None if cy is None else round(cy, 5),
            "cam_th_deg": None if cth is None else round(cth, 3),
            "ekf_x": round(ex, 5),
            "ekf_y": round(ey, 5),
            "ekf_th_deg": round(eth, 3),
            "sigma_x": round(sx, 5),
            "sigma_y": round(sy, 5),
            "sigma_th_deg": round(sth, 3),
            "d_mahal": None if d_mahal is None else round(float(d_mahal), 4),
            "erro_pos_odo_m": None if err_p_odo is None else round(err_p_odo, 5),
            "erro_th_odo_deg": None if err_th_odo is None else round(err_th_odo, 3),
            "erro_pos_ekf_m": None if err_p_ekf is None else round(err_p_ekf, 5),
            "erro_th_ekf_deg": None if err_th_ekf is None else round(err_th_ekf, 3),
            "alvo_x": None if alvo_xy is None else round(float(alvo_xy[0]), 5),
            "alvo_y": None if alvo_xy is None else round(float(alvo_xy[1]), 5),
        }
        self.registros.append(reg)
        return reg

    def salvar_csv(self) -> str:
        caminho = os.path.join(self.log_dir, f"{self.prefixo}_passos.csv")
        with open(caminho, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.CAMPOS_CSV)
            writer.writeheader()
            for r in self.registros:
                writer.writerow({k: ("" if r[k] is None else r[k]) for k in self.CAMPOS_CSV})
        return caminho

    def salvar_json(self, resumo: Dict[str, Any]) -> str:
        caminho = os.path.join(self.log_dir, f"{self.prefixo}_resumo.json")
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump(resumo, f, indent=2, ensure_ascii=False)
        return caminho

    def salvar_grafico(
        self,
        obstaculos: Optional[List[np.ndarray]] = None,
        limites: Optional[Dict[str, Any]] = None,
        waypoints: Optional[Sequence[Tuple[float, float, Optional[float]]]] = None,
        expandidos: Optional[List[np.ndarray]] = None,
        trajetoria_real: Optional[np.ndarray] = None,
    ) -> str:
        caminho = os.path.join(self.log_dir, f"{self.prefixo}_grafico.png")
        try:
            self._plotar_matplotlib(
                caminho, obstaculos, limites, waypoints, expandidos, trajetoria_real
            )
        except ImportError:
            self._plotar_opencv(
                caminho, obstaculos, limites, waypoints, expandidos, trajetoria_real
            )
        return caminho

    def _extrair_series(self) -> Dict[str, Any]:
        ts = np.array([r["t_s"] for r in self.registros], dtype=float)
        odo = np.array([[r["odo_x"], r["odo_y"], r["odo_th_deg"]] for r in self.registros], dtype=float)
        ekf = np.array([[r["ekf_x"], r["ekf_y"], r["ekf_th_deg"]] for r in self.registros], dtype=float)
        sig = np.array([[r["sigma_x"], r["sigma_y"], r["sigma_th_deg"]] for r in self.registros], dtype=float)
        cam_ok = [r for r in self.registros if r["cam_x"] is not None and r["evento"] in ("corr", "sequestro_recuperado")]
        cam_out = [r for r in self.registros if r["cam_x"] is not None and r["evento"] == "outlier"]
        return {"t": ts, "odo": odo, "ekf": ekf, "sig": sig, "cam_ok": cam_ok, "cam_out": cam_out}

    def _plotar_matplotlib(
        self,
        caminho: str,
        obstaculos: Optional[List[np.ndarray]],
        limites: Optional[Dict[str, Any]],
        waypoints: Optional[Sequence[Tuple[float, float, Optional[float]]]],
        expandidos: Optional[List[np.ndarray]],
        trajetoria_real: Optional[np.ndarray],
    ) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon

        if not self.registros:
            return
        s = self._extrair_series()

        fig = plt.figure(figsize=(15, 8))
        gs = fig.add_gridspec(2, 3)
        ax = fig.add_subplot(gs[:, :2])

        contorno = limites_mesa.contorno_de_limites(limites) if limites else None
        if contorno is not None:
            ax.add_patch(Polygon(contorno, closed=True, fill=False, edgecolor="k", lw=2, label="Mesa (fita)"))
        if expandidos:
            for i, p in enumerate(expandidos):
                ax.add_patch(Polygon(p, closed=True, facecolor="0.88", edgecolor="r", ls="--", lw=1.0,
                                     label="Minkowski" if i == 0 else None))
        if obstaculos:
            for i, p in enumerate(obstaculos):
                ax.add_patch(Polygon(p, closed=True, facecolor="tab:red", alpha=0.45, edgecolor="k",
                                     label="Obstáculo" if i == 0 else None))
        if waypoints:
            wxy = np.array([[w[0], w[1]] for w in waypoints], dtype=float)
            ax.plot(wxy[:, 0], wxy[:, 1], "k--o", ms=5, lw=1.2, label="Waypoints")
        if trajetoria_real is not None and len(trajetoria_real) > 0:
            ax.plot(trajetoria_real[:, 0], trajetoria_real[:, 1], "g-", lw=2.2, label="Real (sim)")
        ax.plot(s["odo"][:, 0], s["odo"][:, 1], color="tab:orange", lw=1.6, label="Odometria pura")
        ax.plot(s["ekf"][:, 0], s["ekf"][:, 1], "b-", lw=1.8, label="EKF")
        if s["cam_ok"]:
            cxy = np.array([[r["cam_x"], r["cam_y"]] for r in s["cam_ok"]])
            ax.plot(cxy[:, 0], cxy[:, 1], "g^", ms=6, label="Câmera (aceita)")
        if s["cam_out"]:
            oxy = np.array([[r["cam_x"], r["cam_y"]] for r in s["cam_out"]])
            ax.plot(oxy[:, 0], oxy[:, 1], "mx", ms=8, label="Câmera (outlier)")

        if limites:
            ax.set_xlim(limites.get("x_min", 0.0), limites.get("x_max", 2.5))
            ax.set_ylim(limites.get("y_min", 0.0), limites.get("y_max", 1.21))
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"Navegação EKF — modo: {self.modo}")

        ax2 = fig.add_subplot(gs[0, 2])
        if s["cam_ok"]:
            tc = [r["t_s"] for r in s["cam_ok"]]
            eo = [r["erro_pos_odo_m"] * 100.0 for r in s["cam_ok"]]
            ee = [r["erro_pos_ekf_m"] * 100.0 for r in s["cam_ok"]]
            ax2.plot(tc, eo, "-o", color="tab:orange", ms=4, label="Erro Odometria [cm]")
            ax2.plot(tc, ee, "-s", color="b", ms=4, label="Erro EKF [cm]")
        sig_xy_cm = np.hypot(s["sig"][:, 0], s["sig"][:, 1]) * 100.0
        ax2.plot(s["t"], sig_xy_cm, "b--", alpha=0.6, label="σ_xy EKF [cm]")
        ax2.set_title("Erro de posição & incerteza σ_xy")
        ax2.set_ylabel("[cm]")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8)

        ax3 = fig.add_subplot(gs[1, 2])
        if s["cam_ok"]:
            tc = [r["t_s"] for r in s["cam_ok"]]
            eto = [r["erro_th_odo_deg"] for r in s["cam_ok"]]
            ete = [r["erro_th_ekf_deg"] for r in s["cam_ok"]]
            ax3.plot(tc, eto, "-o", color="tab:orange", ms=4, label="Erro θ Odometria [°]")
            ax3.plot(tc, ete, "-s", color="b", ms=4, label="Erro θ EKF [°]")
        ax3.plot(s["t"], s["sig"][:, 2], "b--", alpha=0.6, label="σ_θ EKF [°]")
        ax3.set_title("Erro angular & incerteza σ_θ")
        ax3.set_xlabel("t [s]")
        ax3.set_ylabel("[°]")
        ax3.grid(True, alpha=0.3)
        ax3.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(caminho, dpi=120)
        plt.close(fig)

    def _plotar_opencv(
        self,
        caminho: str,
        obstaculos: Optional[List[np.ndarray]],
        limites: Optional[Dict[str, Any]],
        waypoints: Optional[Sequence[Tuple[float, float, Optional[float]]]],
        expandidos: Optional[List[np.ndarray]],
        trajetoria_real: Optional[np.ndarray],
    ) -> None:
        """Fallback OpenCV em painel duplo: mapa da mesa + evolução de erro/incerteza."""
        if not self.registros:
            return
        s = self._extrair_series()

        W, H = 1440, 760
        img = np.full((H, W, 3), 250, dtype=np.uint8)

        # Painel esquerdo: mapa 2D da mesa
        map_x0, map_y0, map_w, map_h = 55, 65, 900, 460
        x_min = float((limites or {}).get("x_min", 0.0))
        x_max = float((limites or {}).get("x_max", 2.5))
        y_min = float((limites or {}).get("y_min", 0.0))
        y_max = float((limites or {}).get("y_max", 1.21))
        escala = min(map_w / max(x_max - x_min, 1e-6), map_h / max(y_max - y_min, 1e-6))
        ox_px = map_x0 + int(0.5 * (map_w - (x_max - x_min) * escala))
        oy_px = map_y0 + int(0.5 * (map_h - (y_max - y_min) * escala))
        h_box = int(round((y_max - y_min) * escala))
        w_box = int(round((x_max - x_min) * escala))

        def m2px(pts: np.ndarray) -> np.ndarray:
            arr = np.asarray(pts, dtype=float).reshape(-1, 2)
            px = np.round(ox_px + (arr[:, 0] - x_min) * escala).astype(np.int32)
            py = np.round(oy_px + h_box - (arr[:, 1] - y_min) * escala).astype(np.int32)
            return np.column_stack([px, py])

        cv2.rectangle(img, (ox_px, oy_px), (ox_px + w_box, oy_px + h_box), (210, 210, 210), 1)
        # Grade métrica a cada 0.5 m
        gx = math.ceil(x_min * 2) / 2.0
        while gx <= x_max + 1e-6:
            p1 = m2px(np.array([[gx, y_min]]))[0]
            p2 = m2px(np.array([[gx, y_max]]))[0]
            cv2.line(img, tuple(p1), tuple(p2), (235, 235, 235), 1)
            cv2.putText(img, f"{gx:.1f}", (p1[0] - 12, oy_px + h_box + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
            gx += 0.5
        gy = math.ceil(y_min * 2) / 2.0
        while gy <= y_max + 1e-6:
            p1 = m2px(np.array([[x_min, gy]]))[0]
            p2 = m2px(np.array([[x_max, gy]]))[0]
            cv2.line(img, tuple(p1), tuple(p2), (235, 235, 235), 1)
            cv2.putText(img, f"{gy:.1f}", (ox_px - 36, p1[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
            gy += 0.5

        if expandidos:
            for pol in expandidos:
                pts = m2px(pol)
                cv2.fillPoly(img, [pts], (230, 230, 245))
                cv2.polylines(img, [pts], True, (110, 110, 220), 1, cv2.LINE_AA)
        if obstaculos:
            for pol in obstaculos:
                pts = m2px(pol)
                cv2.fillPoly(img, [pts], (120, 120, 220))
                cv2.polylines(img, [pts], True, (40, 40, 140), 2, cv2.LINE_AA)
        contorno = limites_mesa.contorno_de_limites(limites) if limites else None
        if contorno is not None:
            cv2.polylines(img, [m2px(contorno)], True, (40, 40, 40), 2, cv2.LINE_AA)

        if waypoints and len(waypoints) >= 1:
            wpts = m2px(np.array([[w[0], w[1]] for w in waypoints], dtype=float))
            if len(wpts) >= 2:
                cv2.polylines(img, [wpts], False, (90, 90, 90), 1, cv2.LINE_AA)
            for p in wpts:
                cv2.circle(img, tuple(p), 5, (60, 60, 60), 1, cv2.LINE_AA)

        if trajetoria_real is not None and len(trajetoria_real) >= 2:
            cv2.polylines(img, [m2px(trajetoria_real[:, :2])], False, (40, 165, 40), 3, cv2.LINE_AA)
        if len(s["odo"]) >= 2:
            cv2.polylines(img, [m2px(s["odo"][:, :2])], False, (0, 140, 255), 2, cv2.LINE_AA)
        if len(s["ekf"]) >= 2:
            cv2.polylines(img, [m2px(s["ekf"][:, :2])], False, (210, 70, 20), 2, cv2.LINE_AA)

        for r in s["cam_ok"]:
            p = m2px(np.array([[r["cam_x"], r["cam_y"]]]))[0]
            cv2.drawMarker(img, tuple(p), (0, 150, 0), cv2.MARKER_TRIANGLE_UP, 9, 2)
        for r in s["cam_out"]:
            p = m2px(np.array([[r["cam_x"], r["cam_y"]]]))[0]
            cv2.drawMarker(img, tuple(p), (180, 0, 180), cv2.MARKER_TILTED_CROSS, 10, 2)

        cv2.putText(img, f"Navegacao EKF - modo: {self.modo} (x [m] vs y [m])", (map_x0, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA)

        # Legenda abaixo do mapa
        leg_y = oy_px + h_box + 55
        itens = [
            ((40, 165, 40), "Real (sim)"),
            ((0, 140, 255), "Odometria pura"),
            ((210, 70, 20), "EKF"),
            ((0, 150, 0), "Camera (aceita)"),
            ((180, 0, 180), "Camera (outlier)"),
            ((60, 60, 60), "Waypoints"),
        ]
        lx = map_x0
        for cor, rotulo in itens:
            cv2.line(img, (lx, leg_y - 5), (lx + 24, leg_y - 5), cor, 3)
            cv2.putText(img, rotulo, (lx + 30, leg_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
            lx += 145

        # Painel direito superior: erro de posição e sigma_xy [cm]
        def desenhar_serie(x0, y0, pw, ph, titulo, unidade, series):
            cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (200, 200, 200), 1)
            cv2.putText(img, titulo, (x0, y0 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
            all_t = np.concatenate([t for t, _, _, _ in series if len(t) > 0]) if series else np.array([0.0, 1.0])
            all_y = np.concatenate([y for _, y, _, _ in series if len(y) > 0]) if series else np.array([0.0, 1.0])
            t_min = float(np.min(all_t)) if len(all_t) else 0.0
            t_max = max(t_min + 1e-3, float(np.max(all_t)) if len(all_t) else 1.0)
            y_lo = 0.0
            y_hi = max(1.0, float(np.max(all_y)) * 1.15) if len(all_y) else 1.0

            for k in range(5):
                frac = k / 4.0
                yy = int(round(y0 + ph - frac * ph))
                cv2.line(img, (x0, yy), (x0 + pw, yy), (238, 238, 238), 1)
                val = y_lo + frac * (y_hi - y_lo)
                cv2.putText(img, f"{val:.1f}", (x0 - 44, yy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)

            ly = y0 + 18
            for t_arr, y_arr, cor, rot in series:
                if len(t_arr) >= 2:
                    pts = np.column_stack([
                        np.round(x0 + (t_arr - t_min) / (t_max - t_min) * pw).astype(np.int32),
                        np.round(y0 + ph - np.clip((y_arr - y_lo) / (y_hi - y_lo), 0.0, 1.0) * ph).astype(np.int32),
                    ])
                    cv2.polylines(img, [pts], False, cor, 2, cv2.LINE_AA)
                elif len(t_arr) == 1:
                    px = int(round(x0 + (t_arr[0] - t_min) / (t_max - t_min) * pw))
                    py = int(round(y0 + ph - np.clip((y_arr[0] - y_lo) / (y_hi - y_lo), 0.0, 1.0) * ph))
                    cv2.circle(img, (px, py), 4, cor, -1)
                cv2.putText(img, rot, (x0 + 8, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, cor, 1, cv2.LINE_AA)
                ly += 16
            cv2.putText(img, f"t: {t_min:.1f}s .. {t_max:.1f}s ({unidade})", (x0, y0 + ph + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1, cv2.LINE_AA)

        tc = np.array([r["t_s"] for r in s["cam_ok"]], dtype=float)
        eo = np.array([r["erro_pos_odo_m"] * 100.0 for r in s["cam_ok"]], dtype=float)
        ee = np.array([r["erro_pos_ekf_m"] * 100.0 for r in s["cam_ok"]], dtype=float)
        sig_xy = np.hypot(s["sig"][:, 0], s["sig"][:, 1]) * 100.0

        desenhar_serie(
            1020, 75, 380, 260,
            "Erro de posicao & sigma_xy [cm]", "cm",
            [
                (tc, eo, (0, 140, 255), "Odometria [cm]"),
                (tc, ee, (210, 70, 20), "EKF [cm]"),
                (s["t"], sig_xy, (140, 140, 140), "sigma_xy [cm]"),
            ],
        )

        eto = np.array([r["erro_th_odo_deg"] for r in s["cam_ok"]], dtype=float)
        ete = np.array([r["erro_th_ekf_deg"] for r in s["cam_ok"]], dtype=float)
        desenhar_serie(
            1020, 415, 380, 260,
            "Erro de orientacao & sigma_th [deg]", "deg",
            [
                (tc, eto, (0, 140, 255), "Odometria [deg]"),
                (tc, ete, (210, 70, 20), "EKF [deg]"),
                (s["t"], s["sig"][:, 2], (140, 140, 140), "sigma_th [deg]"),
            ],
        )

        cv2.imwrite(caminho, img)


# ==============================================================================
# 6. PLANEJAMENTO E TRAJETÓRIAS FIXAS
# ==============================================================================
def carregar_trajetoria_json(
    caminho: str, alvo_theta_final: Optional[float] = None
) -> Tuple[List[Tuple[float, float, Optional[float]]], Dict[str, Any]]:
    """Carrega `trajetoria.json` mantendo `th_deg=None` nos waypoints intermediários."""
    with open(caminho, "r", encoding="utf-8") as f:
        dados = json.load(f)

    pontos_xy = dados.get("trajetoria_xy_m")
    if not pontos_xy and "trajetoria_xytheta" in dados:
        pontos_xy = [[p[0], p[1]] for p in dados["trajetoria_xytheta"]]
    if not pontos_xy or len(pontos_xy) < 2:
        raise ValueError(f"Arquivo '{caminho}' não contém waypoints válidos.")

    wps: List[Tuple[float, float, Optional[float]]] = []
    # Ignora índice 0 (ponto inicial) para obter os waypoints de destino
    for i, p in enumerate(pontos_xy[1:]):
        eh_ultimo = i == (len(pontos_xy) - 2)
        th = alvo_theta_final if eh_ultimo else None
        wps.append((float(p[0]), float(p[1]), th))
    return wps, dados


def salvar_trajetoria_json(
    caminho: str,
    caminho_pts: np.ndarray,
    inicio: Sequence[float],
    objetivo: Sequence[float],
    theta_inicial_deg: float,
    sucesso: bool,
    passo: float = 0.02,
    d0: float = 0.15,
    peso_rep: float = 5.0,
    raio_robo: float = 0.07,
    margem: float = 0.04,
    max_pontos: int = gt.MAX_PONTOS_TRAJETORIA,
    fator_odometria: float = 1.0,
) -> None:
    """Salva trajetória no formato compatível com `trajetoria.json`."""
    dados = {
        "inicio_xy_m": [round(float(inicio[0]), 5), round(float(inicio[1]), 5)],
        "objetivo_xy_m": [round(float(objetivo[0]), 5), round(float(objetivo[1]), 5)],
        "theta_inicial_robo_rad": round(deg_para_rad_norm(theta_inicial_deg), 4),
        "theta_inicial_robo_graus": round(float(theta_inicial_deg), 2),
        "metodo": "grid",
        "passo_grid_m": float(passo),
        "d0_brushfire_m": float(d0),
        "peso_rep_brushfire": float(peso_rep),
        "sucesso": bool(sucesso),
        "num_pontos": int(len(caminho_pts)),
        "num_waypoints": int(max(0, len(caminho_pts) - 1)),
        "max_waypoints": int(max_pontos - 1),
        "raio_robo_m": float(raio_robo),
        "margem_seguranca_m": float(margem),
        "raio_inflado_m": round(float(raio_robo + margem), 5),
        "fator_odometria": float(fator_odometria),
        "trajetoria_xy_m": np.asarray(caminho_pts, dtype=float).round(5).tolist(),
        "trajetoria_xytheta": [
            [round(float(x), 5), round(float(y), 5), 0.0]
            for x, y in caminho_pts
        ],
    }
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, indent=4)


def planejar_caminho_mapa(
    inicio_xy: Sequence[float],
    objetivo_xy: Sequence[float],
    obstaculos: List[np.ndarray],
    limites: Dict[str, Any],
    passo: float = 0.02,
    d0: float = 0.15,
    peso_rep: float = 5.0,
    raio_robo: float = 0.07,
    margem: float = 0.04,
    max_pontos: int = gt.MAX_PONTOS_TRAJETORIA,
    suavizar: bool = True,
) -> Tuple[np.ndarray, bool, List[np.ndarray], Dict[str, Any]]:
    """Executa Minkowski + Grid + Brushfire + Potencial + A* via `gerar_trajetoria.py`."""
    raio = float(raio_robo) + float(margem)
    expandidos = gt.expandir_obstaculos(obstaculos, raio, limites)
    limites_c = gt.encolher_limites(limites, raio)

    # Valida se início e objetivo estão dentro da mesa (evita clip silencioso em _celula)
    if limites and not limites_mesa.ponto_dentro(objetivo_xy, limites):
        return np.array([np.asarray(inicio_xy, dtype=float)]), False, expandidos, limites_c

    caminho, sucesso = gt.plan_grid(
        inicio_xy,
        objetivo_xy,
        expandidos,
        limites_c,
        passo=passo,
        suavizar=suavizar,
        min_pontos=0,
        max_pontos=min(max_pontos, gt.MAX_PONTOS_TRAJETORIA),
        d0_rep=d0,
        peso_rep=peso_rep,
    )
    return caminho, bool(sucesso), expandidos, limites_c


def verificar_colisoes_trajetoria(
    pontos_xy: np.ndarray,
    obstaculos: List[np.ndarray],
    limites: Optional[Dict[str, Any]],
    passo: float = 0.005,
) -> Dict[str, Any]:
    """Verifica se algum segmento ou ponto da trajetória colide com obstáculos ou sai do contorno."""
    pts = np.asarray(pontos_xy, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return {"livre": True, "segmentos_colisao": [], "pontos_fora_mesa": 0, "pontos_em_obstaculo": 0}

    fora_mesa = 0
    em_obs = 0
    for p in pts:
        if limites and not limites_mesa.ponto_dentro(p, limites):
            fora_mesa += 1
        if any(gt.ponto_dentro_poligono(p, o) for o in obstaculos):
            em_obs += 1

    segs_col = []
    for i in range(len(pts) - 1):
        if not gt._visada_poligonos(pts[i], pts[i + 1], obstaculos, limites, passo=passo):
            segs_col.append(i)

    return {
        "livre": (fora_mesa == 0 and em_obs == 0 and len(segs_col) == 0),
        "segmentos_colisao": segs_col,
        "pontos_fora_mesa": int(fora_mesa),
        "pontos_em_obstaculo": int(em_obs),
    }


def gerar_waypoints_trajetoria_fixa(
    tipo: str,
    pose_inicial: Tuple[float, float, float],
    obstaculos: Optional[List[np.ndarray]] = None,
    limites: Optional[Dict[str, Any]] = None,
    comprimento_m: float = 0.80,
    num_waypoints: int = 4,
    alvo_theta_final: Optional[float] = None,
) -> List[Tuple[float, float, Optional[float]]]:
    """Gera waypoints para os Experimentos 2 (`reta`) e 3 (`curva`) dentro da área livre da mesa."""
    x0, y0, _ = pose_inicial
    n = max(2, int(num_waypoints))

    if tipo == "reta":
        # Por padrão, uma reta limpa na parte superior livre da mesa ou a partir de (x0, y0)
        # Se estamos no mapa padrão (x0 ≈ 1.83, y0 ≈ 0.62 com obstáculo em x ∈ [1.14, 1.59], y ∈ [0.19, 0.81]),
        # escolhe direção livre (ex.: para +y ou ao longo de y=0.98 se começar lá, ou direção sem obstáculo).
        candidatos = [
            # Reta horizontal para -x (se livre)
            [(x0 - comprimento_m * (k / n), y0) for k in range(1, n + 1)],
            # Reta horizontal para +x (se livre)
            [(x0 + comprimento_m * (k / n), y0) for k in range(1, n + 1)],
            # Reta diagonal/vertical na região livre à direita (x ≈ 1.83 -> y=1.02)
            [(x0 - 0.15 * (k / n), min(1.02, y0 + 0.38 * (k / n))) for k in range(1, n + 1)],
        ]
        escolhido = candidatos[0]
        if obstaculos is not None and limites is not None:
            exp = gt.expandir_obstaculos(obstaculos, 0.10, limites)
            lim_c = gt.encolher_limites(limites, 0.10)
            for cand in candidatos:
                pts = np.vstack([[x0, y0], cand])
                if verificar_colisoes_trajetoria(pts, exp, lim_c)["livre"]:
                    escolhido = cand
                    break
            else:
                # Fallback garantido sem colisão na faixa livre superior da mesa
                escolhido = [
                    (round(1.90 - 0.25 * k, 4), 0.98)
                    for k in range(1, min(n, 5) + 1)
                ]
    elif tipo == "curva":
        # Experimento 3: arco suave contornando por cima a área livre da mesa
        # (da posição atual subindo suavemente para a esquerda e descendo no lado esquerdo)
        if x0 > 1.4 and y0 < 0.85:
            angulos = np.linspace(0.0, math.pi, max(4, n + 1))[1:]
            cx, cy = 1.32, 0.62
            rx, ry = max(0.35, min(0.52, abs(x0 - cx))), 0.36
            escolhido = [(float(cx + rx * math.cos(a)), float(cy + ry * math.sin(a))) for a in angulos]
        else:
            angulos = np.linspace(-math.pi / 2, math.pi / 2, max(4, n + 1))[1:]
            r = min(0.30, comprimento_m / 2.0)
            escolhido = [(float(x0 + r * math.cos(a)), float(y0 + r + r * math.sin(a))) for a in angulos]
    else:
        raise ValueError(f"Tipo de trajetória fixa desconhecido: {tipo}")

    wps: List[Tuple[float, float, Optional[float]]] = []
    for i, (wx, wy) in enumerate(escolhido):
        eh_ultimo = i == (len(escolhido) - 1)
        wps.append((round(wx, 4), round(wy, 4), alvo_theta_final if eh_ultimo else None))
    return wps


def carregar_waypoints_csv(
    caminho_csv: str, alvo_theta_final: Optional[float] = None
) -> List[Tuple[float, float, Optional[float]]]:
    """Lê waypoints de um CSV (`x,y` ou `x,y,th` com `th` opcional)."""
    wps: List[Tuple[float, float, Optional[float]]] = []
    with open(caminho_csv, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = [t.strip() for t in s.replace(";", ",").split(",") if t.strip() != ""]
            if len(toks) < 2:
                continue
            try:
                x = float(toks[0])
                y = float(toks[1])
            except ValueError:
                continue  # ignora cabeçalho
            th = None
            if len(toks) >= 3 and toks[2].lower() not in ("none", "livre", "-"):
                th = float(toks[2])
            wps.append((x, y, th))
    if wps and alvo_theta_final is not None and wps[-1][2] is None:
        wps[-1] = (wps[-1][0], wps[-1][1], alvo_theta_final)
    return wps


# ==============================================================================
# 7. EXECUTOR DE WAYPOINTS EM MALHA FECHADA COM EKF
# ==============================================================================
class NavegadorEKF:
    """Coordena o controlador de alto nível (`PositionController`), o `EKFTracker`
    e a câmera fixa (`CameraTracker`) em malha fechada waypoint a waypoint.
    """

    def __init__(
        self,
        robot: RFRobotLink,
        camera: Optional[Any],
        tracker: EKFTracker,
        logger: ExperimentLogger,
        nav_cfg: Optional[NavConfig] = None,
        hlc_cfg: Optional[ps.HLCConfig] = None,
    ):
        self.robot = robot
        self.camera = camera
        self.tracker = tracker
        self.logger = logger
        self.nav_cfg = nav_cfg or NavConfig()
        self.hlc_cfg = hlc_cfg or ps.HLCConfig()
        self.ctrl = ps.PositionController(self.hlc_cfg)

    def _ler_camera_com_tentativas(self) -> Optional[Tuple[float, float, float]]:
        if self.camera is None:
            return None
        for k in range(max(1, self.nav_cfg.cam_tentativas)):
            pose = self.camera.ler_pose()
            if pose is not None:
                return pose
            if k + 1 < self.nav_cfg.cam_tentativas and self.nav_cfg.cam_intervalo_s > 0:
                time.sleep(self.nav_cfg.cam_intervalo_s)
        return None

    def _consumir_odometria_pendente(
        self, wp_idx: int, tentativa: int, alvo_xy: Optional[Tuple[float, float]], registrar: bool = False
    ) -> Optional[ps.Odom]:
        """Processa todos os pacotes `<O,...>` pendentes em ordem e retorna o mais recente."""
        pacotes = self.robot.drain_odom()
        ultimo = None
        for odom in pacotes:
            self.tracker.processar_odometria(odom.x, odom.y, odom.th_deg)
            ultimo = odom
        if ultimo is not None and registrar:
            self.logger.registrar(
                self.tracker, evento="pred", wp_idx=wp_idx, tentativa=tentativa, alvo_xy=alvo_xy
            )
        return ultimo

    def ir_para_waypoint_aberto(
        self,
        wx: float,
        wy: float,
        wth_deg: Optional[float],
        wp_idx: int = 0,
        tentativa: int = 1,
    ) -> Tuple[bool, Optional[ps.Odom], float]:
        """Executa o deslocamento até `(wx, wy, wth_deg)` usando o controlador de alto nível
        e acumulando `ekf_pred` continuamente com cada pacote `<O,...>`.

        Retorna `(chegou, ultima_odom, duracao_s)`.
        """
        cfg = self.hlc_cfg
        self.ctrl.set_target((wx, wy, wth_deg))
        t0 = time.monotonic()
        last_odom_t = t0
        next_tick = time.perf_counter()
        ultima_odom: Optional[ps.Odom] = None
        passo_log = 0

        try:
            while (time.monotonic() - t0) < self.nav_cfg.timeout_wp_s:
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(next_tick - now)
                next_tick = max(next_tick + cfg.loop_dt, time.perf_counter())

                odom = self._consumir_odometria_pendente(
                    wp_idx=wp_idx,
                    tentativa=tentativa,
                    alvo_xy=(wx, wy),
                    registrar=(passo_log % 5 == 0),
                )
                passo_log += 1

                if odom is not None:
                    ultima_odom = odom
                    last_odom_t = time.monotonic()
                elif (time.monotonic() - last_odom_t) > cfg.odom_watchdog_s:
                    self.robot.send_v(0.0, 0.0)
                    continue
                else:
                    continue

                v, w, done = self.ctrl.step(odom)
                if done:
                    self.robot.send_v(0.0, 0.0)
                    return True, ultima_odom, time.monotonic() - t0

                self.robot.send_v(v, w)
        finally:
            self.robot.send_v(0.0, 0.0)
            self.ctrl.set_target(None)

        return False, ultima_odom, time.monotonic() - t0

    def estabilizar_e_corrigir_ekf(
        self,
        wp_idx: int,
        tentativa: int,
        alvo_xy: Optional[Tuple[float, float]],
        sincronizar_z: Optional[bool] = None,
    ) -> ResultadoCorrecao:
        """Para o robô (`<V,0,0>`), aguarda estabilização, lê câmera, aplica `ekf_corr`
        e sincroniza a pose interna do robô com `<Z, x_ekf, y_ekf, theta_ekf_deg>`.
        """
        self.robot.send_v(0.0, 0.0)

        # Aguarda estabilização mecânica ainda drenando odometria residual
        t_fim = time.monotonic() + max(0.0, self.nav_cfg.tempo_estabilizacao_s)
        while time.monotonic() < t_fim:
            self._consumir_odometria_pendente(wp_idx, tentativa, alvo_xy, registrar=False)
            time.sleep(min(0.01, max(0.0, t_fim - time.monotonic())))
        self._consumir_odometria_pendente(wp_idx, tentativa, alvo_xy, registrar=True)

        # Leitura da câmera fixa superior e correção EKF
        pose_cam = self._ler_camera_com_tentativas()
        res = self.tracker.corrigir_camera(pose_cam)

        self.logger.registrar(
            self.tracker,
            evento=res.evento,
            wp_idx=wp_idx,
            tentativa=tentativa,
            pose_cam=res.pose_cam,
            d_mahal=res.d_mahal,
            alvo_xy=alvo_xy,
        )

        # Se veio um outlier, faz leituras rápidas de confirmação:
        # - Se foi ruído pontual, a próxima leitura normal corrige o EKF;
        # - Se o robô foi "sequestrado", N leituras consistentes acionam recuperação imediata.
        if res.evento == "outlier" and self.camera is not None:
            extras = max(0, self.tracker.cfg.sequestro_consecutivos - 1)
            for _ in range(extras):
                if self.nav_cfg.cam_intervalo_s > 0:
                    time.sleep(self.nav_cfg.cam_intervalo_s)
                pose_conf = self._ler_camera_com_tentativas()
                res = self.tracker.corrigir_camera(pose_conf)
                self.logger.registrar(
                    self.tracker,
                    evento=res.evento,
                    wp_idx=wp_idx,
                    tentativa=tentativa,
                    pose_cam=res.pose_cam,
                    d_mahal=res.d_mahal,
                    alvo_xy=alvo_xy,
                )
                if res.aceita:
                    break

        # Atualiza odometria interna do robô com a pose corrigida do EKF (quando houve correção aceita)
        deve_sync = self.nav_cfg.sincronizar_z_apos_correcao if sincronizar_z is None else sincronizar_z
        if deve_sync and res.aceita:
            x_ekf, y_ekf, th_ekf_deg = self.tracker.pose_ekf_deg()
            self.robot.set_pose_e_sincronizar(self.tracker, x_ekf, y_ekf, th_ekf_deg)

        return res

    def executar_waypoint_malha_fechada(
        self,
        wx: float,
        wy: float,
        wth_deg: Optional[float],
        wp_idx: int,
    ) -> Dict[str, Any]:
        """Executa um waypoint com reenvio automático enquanto `dist(ekf, alvo) > tol`."""
        tentativas_info = []
        alcancado = False
        dist_final = float("inf")

        for tentativa in range(1, self.nav_cfg.max_tentativas_wp + 1):
            chegou_ctrl, _, dur_s = self.ir_para_waypoint_aberto(
                wx, wy, wth_deg, wp_idx=wp_idx, tentativa=tentativa
            )
            res = self.estabilizar_e_corrigir_ekf(
                wp_idx=wp_idx, tentativa=tentativa, alvo_xy=(wx, wy)
            )
            x_ekf, y_ekf, th_ekf_deg = self.tracker.pose_ekf_deg()
            dist_final = math.hypot(x_ekf - wx, y_ekf - wy)
            erro_th_alvo = (
                None if wth_deg is None else abs(rad_para_deg_norm(math.radians(th_ekf_deg - wth_deg)))
            )

            tentativas_info.append({
                "tentativa": tentativa,
                "chegou_ctrl": chegou_ctrl,
                "duracao_s": round(dur_s, 3),
                "evento_cam": res.evento,
                "d_mahal": None if res.d_mahal is None else round(res.d_mahal, 3),
                "pose_ekf": [round(x_ekf, 4), round(y_ekf, 4), round(th_ekf_deg, 2)],
                "pose_cam": None if res.pose_cam is None else [round(v, 4) for v in res.pose_cam],
                "dist_alvo_m": round(dist_final, 4),
            })

            if self.nav_cfg.verbose:
                th_str = "livre" if wth_deg is None else f"{wth_deg:.1f}°"
                print(
                    f"  [WP {wp_idx:2d} | tent {tentativa}/{self.nav_cfg.max_tentativas_wp}] "
                    f"alvo=({wx:.3f}, {wy:.3f}, {th_str}) | "
                    f"EKF=({x_ekf:.3f}, {y_ekf:.3f}, {th_ekf_deg:+.1f}°) | "
                    f"dist={dist_final*100:.2f} cm | cam={res.evento}"
                )

            ok_pos = dist_final <= self.nav_cfg.tol_m
            ok_th = (erro_th_alvo is None) or (erro_th_alvo <= self.nav_cfg.tol_th_deg)
            if ok_pos and ok_th:
                alcancado = True
                break

        self.logger.registrar(
            self.tracker,
            evento="wp_alcancado" if alcancado else "wp_limite_tentativas",
            wp_idx=wp_idx,
            tentativa=len(tentativas_info),
            alvo_xy=(wx, wy),
        )
        return {
            "wp_idx": wp_idx,
            "alvo": [wx, wy, wth_deg],
            "alcancado": alcancado,
            "dist_final_m": round(dist_final, 5),
            "tentativas": tentativas_info,
        }

    def executar_sequencia(
        self, waypoints: Sequence[Tuple[float, float, Optional[float]]]
    ) -> Dict[str, Any]:
        """Executa toda a lista de waypoints em malha fechada."""
        t0 = time.monotonic()
        resultados_wp = []
        for idx, (wx, wy, wth) in enumerate(waypoints, start=1):
            res_wp = self.executar_waypoint_malha_fechada(wx, wy, wth, wp_idx=idx)
            resultados_wp.append(res_wp)
        duracao_total = time.monotonic() - t0
        return {
            "duracao_total_s": round(duracao_total, 3),
            "waypoints_total": len(waypoints),
            "waypoints_alcancados": sum(1 for r in resultados_wp if r["alcancado"]),
            "detalhes_waypoints": resultados_wp,
        }


# ==============================================================================
# 8. MÉTRICAS E RELATÓRIOS DOS 4 MODOS
# ==============================================================================
def calcular_metricas_logs(registros: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calcula métricas comparativas (Odometria Pura vs. EKF tendo a Câmera como referência)."""
    validos = [
        r for r in registros
        if r["cam_x"] is not None and r["evento"] in ("corr", "sequestro_recuperado")
    ]
    if not validos:
        return {"n_medicoes_validas": 0}

    eo_pos = np.array([r["erro_pos_odo_m"] for r in validos], dtype=float)
    ee_pos = np.array([r["erro_pos_ekf_m"] for r in validos], dtype=float)
    eo_th = np.array([r["erro_th_odo_deg"] for r in validos], dtype=float)
    ee_th = np.array([r["erro_th_ekf_deg"] for r in validos], dtype=float)

    return {
        "n_medicoes_validas": len(validos),
        "rmse_pos_odo_cm": round(float(np.sqrt(np.mean(eo_pos ** 2)) * 100.0), 3),
        "rmse_pos_ekf_cm": round(float(np.sqrt(np.mean(ee_pos ** 2)) * 100.0), 3),
        "erro_medio_pos_odo_cm": round(float(np.mean(eo_pos) * 100.0), 3),
        "erro_medio_pos_ekf_cm": round(float(np.mean(ee_pos) * 100.0), 3),
        "erro_final_pos_odo_cm": round(float(eo_pos[-1] * 100.0), 3),
        "erro_final_pos_ekf_cm": round(float(ee_pos[-1] * 100.0), 3),
        "rmse_th_odo_deg": round(float(np.sqrt(np.mean(eo_th ** 2))), 3),
        "rmse_th_ekf_deg": round(float(np.sqrt(np.mean(ee_th ** 2))), 3),
        "erro_final_th_odo_deg": round(float(eo_th[-1]), 3),
        "erro_final_th_ekf_deg": round(float(ee_th[-1]), 3),
    }


def executar_modo_waypoint_unico(
    robot: RFRobotLink,
    camera: Optional[Any],
    tracker: EKFTracker,
    logger: ExperimentLogger,
    alvo_x: float,
    alvo_y: float,
    alvo_theta: Optional[float] = None,
    corrigir_fisicamente: bool = False,
    nav_cfg: Optional[NavConfig] = None,
    hlc_cfg: Optional[ps.HLCConfig] = None,
) -> Dict[str, Any]:
    """Executa o modo `--modo waypoint-unico`, comparando Odometria Pura vs. Câmera vs. EKF."""
    nav_cfg = nav_cfg or NavConfig()
    nav = NavegadorEKF(robot, camera, tracker, logger, nav_cfg=nav_cfg, hlc_cfg=hlc_cfg)

    t0 = time.monotonic()
    chegou_aberto, _, dur_aberto = nav.ir_para_waypoint_aberto(
        alvo_x, alvo_y, alvo_theta, wp_idx=1, tentativa=1
    )

    # 1. Pose estimada APENAS pela odometria pura (antes da correção)
    pose_odo_antes = tracker.pose_odo_pura_deg()
    pose_ekf_antes = tracker.pose_ekf_deg()

    # 2 & 3. Estabiliza, lê câmera real e aplica correção EKF
    res_corr = nav.estabilizar_e_corrigir_ekf(
        wp_idx=1, tentativa=1, alvo_xy=(alvo_x, alvo_y), sincronizar_z=corrigir_fisicamente
    )
    pose_cam = res_corr.pose_cam
    pose_ekf_depois = tracker.pose_ekf_deg()

    comparativo: Dict[str, Any] = {
        "alvo": [alvo_x, alvo_y, alvo_theta],
        "chegou_controlador_aberto": chegou_aberto,
        "duracao_aberto_s": round(dur_aberto, 3),
        "pose_odometria_pura": [round(v, 4) for v in pose_odo_antes],
        "pose_ekf_antes_cam": [round(v, 4) for v in pose_ekf_antes],
        "pose_camera": None if pose_cam is None else [round(v, 4) for v in pose_cam],
        "pose_ekf_apos_cam": [round(v, 4) for v in pose_ekf_depois],
        "evento_camera": res_corr.evento,
        "d_mahal": None if res_corr.d_mahal is None else round(res_corr.d_mahal, 4),
    }

    if pose_cam is not None:
        cx, cy, cth = pose_cam
        err_pos_odo_cm = math.hypot(pose_odo_antes[0] - cx, pose_odo_antes[1] - cy) * 100.0
        err_th_odo_deg = abs(rad_para_deg_norm(math.radians(pose_odo_antes[2] - cth)))
        err_pos_ekf_cm = math.hypot(pose_ekf_depois[0] - cx, pose_ekf_depois[1] - cy) * 100.0
        err_th_ekf_deg = abs(rad_para_deg_norm(math.radians(pose_ekf_depois[2] - cth)))
        dist_alvo_cam_inicial_cm = math.hypot(cx - alvo_x, cy - alvo_y) * 100.0

        comparativo.update({
            "erro_estimacao_pos_odo_cm": round(err_pos_odo_cm, 3),
            "erro_estimacao_th_odo_deg": round(err_th_odo_deg, 3),
            "erro_estimacao_pos_ekf_cm": round(err_pos_ekf_cm, 3),
            "erro_estimacao_th_ekf_deg": round(err_th_ekf_deg, 3),
            "erro_fisico_alvo_antes_correcao_cm": round(dist_alvo_cam_inicial_cm, 3),
        })

    # Opcional: correção física em malha fechada até dist <= tol
    if corrigir_fisicamente:
        dist_atual = math.hypot(pose_ekf_depois[0] - alvo_x, pose_ekf_depois[1] - alvo_y)
        tentativas_extra = 0
        while dist_atual > nav_cfg.tol_m and tentativas_extra < max(0, nav_cfg.max_tentativas_wp - 1):
            tentativas_extra += 1
            nav.ir_para_waypoint_aberto(
                alvo_x, alvo_y, alvo_theta, wp_idx=1, tentativa=1 + tentativas_extra
            )
            res_extra = nav.estabilizar_e_corrigir_ekf(
                wp_idx=1, tentativa=1 + tentativas_extra, alvo_xy=(alvo_x, alvo_y), sincronizar_z=True
            )
            pose_ekf_depois = tracker.pose_ekf_deg()
            if res_extra.pose_cam is not None:
                pose_cam = res_extra.pose_cam
            dist_atual = math.hypot(pose_ekf_depois[0] - alvo_x, pose_ekf_depois[1] - alvo_y)

        comparativo["correcao_fisica"] = {
            "tentativas_extras": tentativas_extra,
            "pose_ekf_final": [round(v, 4) for v in pose_ekf_depois],
            "pose_camera_final": None if pose_cam is None else [round(v, 4) for v in pose_cam],
            "erro_fisico_alvo_final_cm": (
                None if pose_cam is None else round(math.hypot(pose_cam[0] - alvo_x, pose_cam[1] - alvo_y) * 100.0, 3)
            ),
            "dist_ekf_alvo_final_cm": round(dist_atual * 100.0, 3),
            "dentro_tolerancia": dist_atual <= nav_cfg.tol_m,
        }

    comparativo["duracao_total_s"] = round(time.monotonic() - t0, 3)

    if nav_cfg.verbose:
        print("\n=== RELATÓRIO WAYPOINT ÚNICO (Odometria Pura vs. EKF | Ref.: Câmera) ===")
        print(f"  Alvo            : ({alvo_x:.3f} m, {alvo_y:.3f} m, {'livre' if alvo_theta is None else f'{alvo_theta:.1f}°'})")
        print(f"  Odometria pura  : x={pose_odo_antes[0]:.4f} m, y={pose_odo_antes[1]:.4f} m, th={pose_odo_antes[2]:+.2f}°")
        if comparativo["pose_camera"] is not None:
            pc = comparativo["pose_camera"]
            print(f"  Câmera (real)   : x={pc[0]:.4f} m, y={pc[1]:.4f} m, th={pc[2]:+.2f}°")
            print(f"  EKF (corrigido) : x={pose_ekf_depois[0]:.4f} m, y={pose_ekf_depois[1]:.4f} m, th={pose_ekf_depois[2]:+.2f}°")
            print(f"  Erro Odometria  : pos = {comparativo['erro_estimacao_pos_odo_cm']:.2f} cm | ang = {comparativo['erro_estimacao_th_odo_deg']:.2f}°")
            print(f"  Erro EKF        : pos = {comparativo['erro_estimacao_pos_ekf_cm']:.2f} cm | ang = {comparativo['erro_estimacao_th_ekf_deg']:.2f}°")
        else:
            print("  Câmera (real)   : NÃO DETECTADO (dropout)")

    return comparativo


def executar_modo_validar_ekf(
    robot: Optional[RFRobotLink],
    camera: Any,
    tracker: EKFTracker,
    logger: ExperimentLogger,
    passos: int = 30,
    intervalo_s: float = 0.2,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Experimento 1: roda o EKF sem acionar motores (parado ou movimento manual),
    validando convergência de `sigma` e recuperação de 'robô sequestrado'.
    """
    sigma_inicial = tracker.sigma_desvio_padrao()
    if robot is not None:
        robot.send_v(0.0, 0.0)

    logger.registrar(tracker, evento="inicio", wp_idx=0, tentativa=0)
    t0 = time.monotonic()

    for k in range(1, max(1, int(passos)) + 1):
        if robot is not None:
            for odom in robot.drain_odom():
                tracker.processar_odometria(odom.x, odom.y, odom.th_deg)
        pose_cam = camera.ler_pose() if camera is not None else None
        res = tracker.corrigir_camera(pose_cam)
        logger.registrar(
            tracker,
            evento=res.evento,
            wp_idx=0,
            tentativa=k,
            pose_cam=res.pose_cam,
            d_mahal=res.d_mahal,
        )
        if verbose and (k == 1 or k == passos or res.evento in ("sequestro_recuperado", "outlier") or k % 5 == 0):
            ex, ey, eth = tracker.pose_ekf_deg()
            sx, sy, sth = tracker.sigma_desvio_padrao()
            print(
                f"  [VAL {k:3d}/{passos}] evento={res.evento:20s} | "
                f"EKF=({ex:.3f}, {ey:.3f}, {eth:+.1f}°) | "
                f"σ=({sx*100:.2f}cm, {sy*100:.2f}cm, {sth:.2f}°)"
            )
        if intervalo_s > 0 and k < passos:
            time.sleep(intervalo_s)

    sigma_final = tracker.sigma_desvio_padrao()
    convergiu = (
        sigma_final[0] < sigma_inicial[0]
        and sigma_final[1] < sigma_inicial[1]
        and sigma_final[2] < sigma_inicial[2]
    )
    return {
        "passos": int(passos),
        "duracao_s": round(time.monotonic() - t0, 3),
        "sigma_inicial": [round(v, 5) for v in sigma_inicial],
        "sigma_final": [round(v, 5) for v in sigma_final],
        "convergiu": bool(convergiu),
        "n_correcoes": tracker.n_correcoes,
        "n_dropouts": tracker.n_dropouts,
        "n_outliers": tracker.n_outliers,
        "n_sequestros_recuperados": tracker.n_sequestros,
        "pose_ekf_final": [round(v, 4) for v in tracker.pose_ekf_deg()],
    }


# ==============================================================================
# 9. FUNÇÃO ORQUESTRADORA DE ALTO NÍVEL (REUTILIZÁVEL POR CLI E TESTES)
# ==============================================================================
def executar_missao(
    args: argparse.Namespace,
    robot: Optional[RFRobotLink] = None,
    camera: Optional[Any] = None,
    trajetoria_real_fn: Optional[Callable[[], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Executa qualquer um dos 4 modos com suporte a injeção de mocks (robot/camera)."""
    # 1. Carrega mapa de obstáculos e limites da mesa
    mapa_path = args.mapa if os.path.isabs(args.mapa) or os.path.exists(args.mapa) else os.path.join(AQUI, args.mapa)
    if os.path.exists(mapa_path):
        obstaculos, limites, robo_mapa = gt.carregar_mapa(mapa_path)
    else:
        obstaculos, limites, robo_mapa = gt.mapa_exemplo()

    # 2. Inicializa câmera (se não injetada e não desativada)
    camera_propria = False
    if camera is None and not getattr(args, "sem_camera", False):
        camera = CameraTracker(
            camera=args.cam,
            calib_mesa_path=args.calib_mesa,
            cam_calib_path=args.calib_camera,
            usar_undistort=not args.sem_undistort,
            descartar_frames=args.descartar_frames,
            offset_theta_graus=args.offset_theta,
            offset_centro_m=args.offset_centro,
        )
        camera_propria = True

    # 3. Determina pose inicial (x0, y0, theta0_deg)
    x0 = float(robo_mapa["x_m"]) if (robo_mapa and "x_m" in robo_mapa) else 1.8315
    y0 = float(robo_mapa["y_m"]) if (robo_mapa and "y_m" in robo_mapa) else 0.6208
    th0_deg = float(robo_mapa["theta_graus"]) if (robo_mapa and "theta_graus" in robo_mapa) else -175.23

    if getattr(args, "inicio", None) is not None:
        x0, y0, th0_deg = float(args.inicio[0]), float(args.inicio[1]), float(args.inicio[2])
    elif getattr(args, "atualizar_pose_camera", False) and camera is not None:
        pose_cam_ini = camera.ler_pose()
        if pose_cam_ini is not None:
            x0, y0, th0_deg = pose_cam_ini
            if not args.silencioso:
                print(f"[CAM] Pose inicial atualizada pela câmera: ({x0:.3f}, {y0:.3f}, {th0_deg:+.1f}°)")
        elif not args.silencioso:
            print("[AVISO] Câmera não detectou o robô na inicialização; mantendo pose de mapa_obstaculos.json.")

    # 4. Configura EKF, Navegação e Logger
    ekf_cfg = EKFConfig(
        sigma0_xy_m=args.sigma0_xy,
        sigma0_th_deg=args.sigma0_th,
        sigma_cam_xy_m=args.sigma_cam_xy,
        sigma_cam_th_deg=args.sigma_cam_th,
        usar_gating=not args.sem_gating,
        mahalanobis_limiar=args.mahalanobis,
        sequestro_consecutivos=args.sequestro_n,
    )
    if args.modo == "validar-ekf":
        # Em validação sem movimento comandado, permite leve processo caso o usuário mova na mão
        ekf_cfg.r_estacionario_xy = 0.002
        ekf_cfg.r_estacionario_th = math.radians(0.5)

    nav_cfg = NavConfig(
        tol_m=args.tol,
        max_tentativas_wp=args.max_tentativas_wp,
        tempo_estabilizacao_s=args.tempo_estabilizacao,
        timeout_wp_s=args.timeout_wp,
        cam_tentativas=args.cam_tentativas,
        cam_intervalo_s=args.cam_intervalo,
        inverter_y_robo=args.inverter_y_robo,
        y_max_mesa_m=float(limites.get("y_max", 1.21)),
        fator_odometria=args.fator_odometria,
        comp_angular_graus=args.comp_angular_graus,
        verbose=not args.silencioso,
    )
    hlc_cfg = ps.HLCConfig(
        eps_pos=args.eps_pos,
        v_max=args.v_max,
        loop_dt=args.loop_dt,
    )

    tracker = EKFTracker(x0, y0, th0_deg, cfg=ekf_cfg)
    logger = ExperimentLogger(modo=args.modo, log_dir=args.log_dir, prefixo=args.prefixo_log)

    # 5. Planejamento / definição de waypoints conforme o modo
    waypoints: List[Tuple[float, float, Optional[float]]] = []
    expandidos: Optional[List[np.ndarray]] = None
    limites_c: Optional[Dict[str, Any]] = None
    info_planejamento: Dict[str, Any] = {}

    if args.modo == "navegar":
        if args.carregar_trajetoria:
            waypoints, dados_traj = carregar_trajetoria_json(
                args.carregar_trajetoria, alvo_theta_final=args.alvo_theta
            )
            raio = args.raio_robo + args.margem
            expandidos = gt.expandir_obstaculos(obstaculos, raio, limites)
            limites_c = gt.encolher_limites(limites, raio)
            caminho_pts = np.vstack([[x0, y0], [[w[0], w[1]] for w in waypoints]])
            info_planejamento = {
                "origem": "carregada",
                "arquivo": args.carregar_trajetoria,
                "num_waypoints": len(waypoints),
                "colisao_cspace": verificar_colisoes_trajetoria(caminho_pts, expandidos, limites_c),
                "colisao_real": verificar_colisoes_trajetoria(caminho_pts, obstaculos, limites),
            }
        else:
            caminho_pts, ok_plan, expandidos, limites_c = planejar_caminho_mapa(
                [x0, y0],
                args.objetivo,
                obstaculos,
                limites,
                passo=args.passo,
                d0=args.d0,
                peso_rep=args.peso_rep,
                raio_robo=args.raio_robo,
                margem=args.margem,
                max_pontos=args.max_pontos,
                suavizar=not args.sem_suavizar,
            )
            if not ok_plan or len(caminho_pts) < 2:
                raise RuntimeError(
                    f"Planejador não encontrou caminho livre de ({x0:.3f}, {y0:.3f}) até {args.objetivo}."
                )
            wps_xy = caminho_pts[1:].copy()
            if abs(args.fator_odometria - 1.0) > 1e-6 or abs(args.comp_angular_graus) > 1e-6:
                wps_xy = gt.compensar_deriva_odometria(
                    np.array([x0, y0], dtype=float),
                    wps_xy,
                    fator_escala=args.fator_odometria,
                    comp_angular_graus=args.comp_angular_graus,
                )
            for i, p in enumerate(wps_xy):
                eh_ult = i == (len(wps_xy) - 1)
                waypoints.append((float(p[0]), float(p[1]), args.alvo_theta if eh_ult else None))

            if args.salvar_trajetoria:
                salvar_trajetoria_json(
                    args.salvar_trajetoria,
                    caminho_pts,
                    [x0, y0],
                    args.objetivo,
                    th0_deg,
                    sucesso=True,
                    passo=args.passo,
                    d0=args.d0,
                    peso_rep=args.peso_rep,
                    raio_robo=args.raio_robo,
                    margem=args.margem,
                    max_pontos=args.max_pontos,
                    fator_odometria=args.fator_odometria,
                )

            info_planejamento = {
                "origem": "planejada",
                "inicio": [round(x0, 4), round(y0, 4), round(th0_deg, 2)],
                "objetivo": [float(args.objetivo[0]), float(args.objetivo[1])],
                "num_waypoints": len(waypoints),
                "comprimento_m": round(float(np.sum(np.linalg.norm(np.diff(caminho_pts, axis=0), axis=1))), 4),
                "colisao_cspace": verificar_colisoes_trajetoria(caminho_pts, expandidos, limites_c),
                "colisao_real": verificar_colisoes_trajetoria(caminho_pts, obstaculos, limites),
            }

    elif args.modo == "waypoint-unico":
        if args.alvo is None:
            raise ValueError("Modo 'waypoint-unico' exige --alvo X Y.")
        waypoints = [(float(args.alvo[0]), float(args.alvo[1]), args.alvo_theta)]

    elif args.modo == "trajetoria-fixa":
        if args.waypoints_csv:
            waypoints = carregar_waypoints_csv(args.waypoints_csv, alvo_theta_final=args.alvo_theta)
        else:
            waypoints = gerar_waypoints_trajetoria_fixa(
                args.tipo,
                (x0, y0, th0_deg),
                obstaculos=obstaculos,
                limites=limites,
                comprimento_m=args.comprimento,
                num_waypoints=args.num_waypoints,
                alvo_theta_final=args.alvo_theta,
            )
        if not waypoints:
            raise ValueError("Nenhum waypoint gerado/carregado para 'trajetoria-fixa'.")

    # 6. Conexão RF (se não injetada e necessária)
    robot_proprio = False
    precisa_robo = (args.modo != "validar-ekf") or (not args.sem_robo)
    try:
        if robot is None and precisa_robo:
            port = args.port
            if args.autodetect:
                port = ps.autodetect_port(port) or port
            robot = RFRobotLink.conectar(
                port=port,
                baud=args.baud,
                timeout=args.timeout_rf,
                inverter_y=args.inverter_y_robo,
                y_max_m=float(limites.get("y_max", 1.21)),
            )
            robot_proprio = True

        if robot is not None:
            ok_hs = robot.handshake()
            if not ok_hs and not args.silencioso:
                print("[AVISO] Handshake <E> não respondeu; continuando mesmo assim.")
            robot.set_pose_e_sincronizar(tracker, x0, y0, th0_deg)

        logger.registrar(tracker, evento="inicializacao", wp_idx=0, tentativa=0)

        # 7. Execução do modo selecionado
        if args.modo in ("navegar", "trajetoria-fixa"):
            nav = NavegadorEKF(robot, camera, tracker, logger, nav_cfg=nav_cfg, hlc_cfg=hlc_cfg)
            resultado_modo = nav.executar_sequencia(waypoints)
        elif args.modo == "waypoint-unico":
            wx, wy, wth = waypoints[0]
            resultado_modo = executar_modo_waypoint_unico(
                robot,
                camera,
                tracker,
                logger,
                alvo_x=wx,
                alvo_y=wy,
                alvo_theta=wth,
                corrigir_fisicamente=args.corrigir_fisicamente,
                nav_cfg=nav_cfg,
                hlc_cfg=hlc_cfg,
            )
        elif args.modo == "validar-ekf":
            resultado_modo = executar_modo_validar_ekf(
                robot,
                camera,
                tracker,
                logger,
                passos=args.passos_validacao,
                intervalo_s=args.intervalo_validacao,
                verbose=not args.silencioso,
            )
        else:
            raise ValueError(f"Modo desconhecido: {args.modo}")

    finally:
        if robot is not None:
            try:
                robot.send_v(0.0, 0.0)
                if robot_proprio:
                    robot.fechar_com_seguranca()
                else:
                    robot.stop()
            except Exception:
                pass
        if camera is not None and camera_propria:
            camera.fechar()

    # 8. Consolida métricas, salva CSV, JSON e gráfico PNG
    metricas = calcular_metricas_logs(logger.registros)
    traj_real = trajetoria_real_fn() if trajetoria_real_fn is not None else None

    resumo = {
        "modo": args.modo,
        "pose_inicial": [round(x0, 4), round(y0, 4), round(th0_deg, 2)],
        "pose_ekf_final": [round(v, 4) for v in tracker.pose_ekf_deg()],
        "pose_odo_pura_final": [round(v, 4) for v in tracker.pose_odo_pura_deg()],
        "sigma_final": [round(v, 5) for v in tracker.sigma_desvio_padrao()],
        "estatisticas_ekf": {
            "n_predicoes": tracker.n_predicoes,
            "n_correcoes": tracker.n_correcoes,
            "n_dropouts": tracker.n_dropouts,
            "n_outliers_rejeitados": tracker.n_outliers,
            "n_sequestros_recuperados": tracker.n_sequestros,
            "n_saltos_odom_descartados": tracker.n_saltos_descartados,
        },
        "planejamento": info_planejamento,
        "waypoints": [[w[0], w[1], w[2]] for w in waypoints],
        "resultado": resultado_modo,
        "metricas_comparativas": metricas,
    }

    csv_path = logger.salvar_csv()
    json_path = logger.salvar_json(resumo)
    png_path = logger.salvar_grafico(
        obstaculos=obstaculos,
        limites=limites,
        waypoints=waypoints,
        expandidos=expandidos,
        trajetoria_real=traj_real,
    )
    resumo["arquivos"] = {"csv": csv_path, "json": json_path, "png": png_path}

    if not args.silencioso:
        print(f"\n[OK] Logs salvos:\n  CSV : {csv_path}\n  JSON: {json_path}\n  PNG : {png_path}")
    return resumo


# ==============================================================================
# 10. CLI
# ==============================================================================
def criar_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Orquestrador de Navegação Autônoma com EKF + Câmera + RF (TEC220 - Roteiro 3)."
    )
    ap.add_argument(
        "--modo",
        choices=["navegar", "waypoint-unico", "trajetoria-fixa", "validar-ekf"],
        default="navegar",
        help="Modo de operação (padrão: navegar).",
    )

    # Mapa e planejamento
    ap.add_argument("--mapa", default="mapa_obstaculos.json", help="Arquivo JSON do mapa da mesa.")
    ap.add_argument("--objetivo", type=float, nargs=2, default=[0.70, 0.60], metavar=("X", "Y"),
                    help="Objetivo [x y] em metros no modo navegar (padrão: 0.70 0.60).")
    ap.add_argument("--inicio", type=float, nargs=3, default=None, metavar=("X", "Y", "TH_DEG"),
                    help="Sobrescreve a pose inicial (x, y, theta_graus).")
    ap.add_argument("--atualizar-pose-camera", action="store_true",
                    help="Lê a pose inicial pela câmera fixa antes de planejar.")
    ap.add_argument("--carregar-trajetoria", default=None,
                    help="Carrega uma trajetória pronta (ex.: trajetoria.json) em vez de replanejar.")
    ap.add_argument("--salvar-trajetoria", default=None,
                    help="Salva a trajetória planejada em formato compatível com trajetoria.json.")
    ap.add_argument("--passo", type=float, default=0.02, help="Passo do grid [m] (padrão: 0.02).")
    ap.add_argument("--d0", type=float, default=0.15, help="Raio do campo repulsivo Brushfire [m].")
    ap.add_argument("--peso-rep", type=float, default=5.0, help="Peso do potencial repulsivo no A*.")
    ap.add_argument("--raio-robo", type=float, default=0.07, help="Raio do robô [m] (Minkowski).")
    ap.add_argument("--margem", type=float, default=0.04, help="Margem de segurança extra [m].")
    ap.add_argument("--max-pontos", type=int, default=gt.MAX_PONTOS_TRAJETORIA,
                    help="Máximo de pontos na trajetória incluindo início (padrão: 16 = 15 WPs).")
    ap.add_argument("--sem-suavizar", action="store_true", help="Desativa suavização do caminho A*.")
    ap.add_argument("--fator-odometria", type=float, default=1.0,
                    help="Fator de escala dos waypoints (padrão: 1.0 com EKF ativo).")
    ap.add_argument("--comp-angular-graus", type=float, default=0.0,
                    help="Compensação angular dos waypoints em graus (padrão: 0.0).")

    # Modo waypoint-unico
    ap.add_argument("--alvo", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="[waypoint-unico] Coordenada (x, y) do waypoint único.")
    ap.add_argument("--alvo-theta", type=float, default=None,
                    help="Orientação final desejada em graus (omitir = livre, sem giro em Fase 2).")
    ap.add_argument("--corrigir-fisicamente", action="store_true",
                    help="[waypoint-unico] Executa também a malha de correção física até dist <= tol.")

    # Modo trajetoria-fixa
    ap.add_argument("--tipo", choices=["reta", "curva"], default="reta",
                    help="[trajetoria-fixa] Tipo de trajetória (Experimentos 2 e 3).")
    ap.add_argument("--waypoints-csv", default=None,
                    help="[trajetoria-fixa] CSV com waypoints (x,y ou x,y,th).")
    ap.add_argument("--comprimento", type=float, default=0.80,
                    help="[trajetoria-fixa] Comprimento aproximado da trajetória [m].")
    ap.add_argument("--num-waypoints", type=int, default=4,
                    help="[trajetoria-fixa] Número de waypoints gerados.")

    # Modo validar-ekf
    ap.add_argument("--passos-validacao", type=int, default=30,
                    help="[validar-ekf] Número de leituras da câmera.")
    ap.add_argument("--intervalo-validacao", type=float, default=0.20,
                    help="[validar-ekf] Intervalo entre leituras [s].")
    ap.add_argument("--sem-robo", action="store_true",
                    help="[validar-ekf] Roda apenas com a câmera, sem abrir porta serial RF.")

    # Câmera
    ap.add_argument("--cam", default="0", help="Índice ou nome da câmera (padrão: 0).")
    ap.add_argument("--calib-mesa", default="calibracao_mesa.json", help="JSON de calibração da mesa.")
    ap.add_argument("--calib-camera", default="calibracao_camera.npz", help="NPZ intrínseco da câmera.")
    ap.add_argument("--sem-undistort", action="store_true", help="Não corrige distorção da lente.")
    ap.add_argument("--descartar-frames", type=int, default=5,
                    help="Frames descartados do buffer antes de cada leitura.")
    ap.add_argument("--offset-theta", type=float, default=0.0, help="Offset angular da câmera [°].")
    ap.add_argument("--offset-centro", type=float, default=0.075, help="Offset marcador->eixo [m].")
    ap.add_argument("--sem-camera", action="store_true", help="Executa sem câmera (apenas predição EKF).")

    # RF / Controle
    ap.add_argument("--port", default=ps.DEFAULT_PORT, help="Porta serial do adaptador RF.")
    ap.add_argument("--baud", type=int, default=ps.DEFAULT_BAUD, help="Baudrate RF (padrão: 57600).")
    ap.add_argument("--timeout-rf", type=float, default=ps.DEFAULT_TMO, help="Timeout de comando RF [s].")
    ap.add_argument("--autodetect", action="store_true", help="Autodetecta a porta USB do adaptador RF.")
    ap.add_argument("--inverter-y-robo", action="store_true", help="Inverte eixo Y e theta do robô.")
    ap.add_argument("--tol", type=float, default=0.05, help="Tolerância de chegada real [m] (padrão: 0.05).")
    ap.add_argument("--max-tentativas-wp", type=int, default=3,
                    help="Máximo de tentativas de correção por waypoint (padrão: 3).")
    ap.add_argument("--tempo-estabilizacao", type=float, default=0.25,
                    help="Tempo parado antes de ler a câmera [s] (padrão: 0.25).")
    ap.add_argument("--timeout-wp", type=float, default=60.0, help="Timeout por tentativa de WP [s].")
    ap.add_argument("--cam-tentativas", type=int, default=3, help="Tentativas de leitura se câmera=None.")
    ap.add_argument("--cam-intervalo", type=float, default=0.05, help="Pausa entre tentativas de câmera [s].")
    ap.add_argument("--eps-pos", type=float, default=0.010, help="Tolerância interna do PositionController [m].")
    ap.add_argument("--v-max", type=float, default=0.20, help="Velocidade linear máxima [m/s].")
    ap.add_argument("--loop-dt", type=float, default=0.010, help="Período do loop de controle [s].")

    # EKF
    ap.add_argument("--sigma0-xy", type=float, default=0.05, help="Desvio padrão inicial xy [m].")
    ap.add_argument("--sigma0-th", type=float, default=8.0, help="Desvio padrão inicial theta [°].")
    ap.add_argument("--sigma-cam-xy", type=float, default=0.015, help="Desvio padrão da câmera xy [m].")
    ap.add_argument("--sigma-cam-th", type=float, default=4.0, help="Desvio padrão da câmera theta [°].")
    ap.add_argument("--mahalanobis", type=float, default=4.5,
                    help="Limiar de gating por distância de Mahalanobis (padrão: 4.5).")
    ap.add_argument("--sequestro-n", type=int, default=3,
                    help="Leituras consistentes fora do gate para recuperação de sequestro (padrão: 3).")
    ap.add_argument("--sem-gating", action="store_true", help="Desativa rejeição de outliers.")

    # Logs
    ap.add_argument("--log-dir", default="logs", help="Diretório de saída dos logs (padrão: logs/).")
    ap.add_argument("--prefixo-log", default=None, help="Prefixo dos arquivos de log.")
    ap.add_argument("--silencioso", action="store_true", help="Reduz mensagens no terminal.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = criar_parser()
    args = ap.parse_args(argv)
    executar_missao(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
