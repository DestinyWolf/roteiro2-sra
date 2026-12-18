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
     - Conversão de pacotes `<O,x,y,th,v,w>` (novo firmware, ou 6 campos legado) em `(delta_s, delta_theta)` com sinal;
     - Rastreamento paralelo de odometria pura (dead-reckoning) para comparação;
     - Ressincronização limpa após `<Z,x,y,th>` (sem saltos falsos);
     - Proteção contra outliers da câmera via gating de distância de Mahalanobis;
     - Recuperação automática de "robô sequestrado" (N inovações altas consistentes).
  4. Controle cinemático de alto nível via novo protocolo RF (`RF_posicao_rv.py`
     como padrão ou `RF_postura_rv.py` via `--controlador postura_rv`, 115200 baud,
     20 Hz, keepalive 10 Hz, `<V,v,w>`, `<P>`, `<Z,x,y,th>`, `<O,x,y,th,v,w>`),
     sem girar para `0°` em waypoints intermediários (`th_deg = None`) e fechando
     a malha por EKF + câmera.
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
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import serial
import serial.tools.list_ports

import RF_posicao_rv as rf_pos
import gerar_mapa as gm
import gerar_trajetoria as gt
import kalman_filter as kf
import limites_mesa


AQUI = os.path.dirname(os.path.abspath(__file__))

DEFAULT_RF_PORT = os.environ.get(
    "RF_PORT", "/dev/ttyUSB0" if sys.platform.startswith("linux") else "COM14"
)
DEFAULT_RF_BAUD = int(os.environ.get("RF_BAUD", "115200"))
DEFAULT_RF_TIMEOUT = float(os.environ.get("RF_TIMEOUT", "2.0"))

# Novo protocolo (RF_posicao_rv.py / RF_postura_rv.py): <O,x,y,th,v,w>
# Aceita também opcionalmente o 6º campo t_ms por compatibilidade.
RX_ODOM_RV_RE = re.compile(
    r"<O,"
    r"([-+0-9.eE]+),([-+0-9.eE]+),([-+0-9.eE]+),"
    r"([-+0-9.eE]+),([-+0-9.eE]+)"
    r"(?:,(\d+))?>"
)


@dataclass
class OdomRV:
    x: float
    y: float
    th_deg: float
    v: float
    w: float
    t_ms: int = 0


def autodetect_rf_port(prefer: str = DEFAULT_RF_PORT) -> Optional[str]:
    ports = list(serial.tools.list_ports.comports())
    names = [p.device for p in ports]
    if prefer in names:
        return prefer
    for p in ports:
        desc = (p.description or "").upper()
        if "USB" in desc or "CH340" in desc or "CP210" in desc or "FTDI" in desc:
            return p.device
    return names[0] if names else None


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

    # Ruído de processo proporcional ao movimento
    # Var(x,y) cresce proporcionalmente a |delta_s|; Var(theta) a |delta_theta| e |delta_s|
    k_xy_por_sqrt_m: float = 0.07          # ~7 cm de desvio padrão acumulado em 1 m
    k_th_por_sqrt_rad: float = 0.22        # acomoda deriva angular em giros sem inflar sigma demais
    k_th_por_sqrt_m: float = math.radians(12.0)  # deriva angular ao andar reto
    r_piso_mov_xy: float = 1e-4            # piso por passo quando há movimento [m]
    r_piso_mov_th: float = math.radians(0.10)    # piso angular discreto por passo [rad]
    r_estacionario_xy: float = 0.0         # ruído por passo quando parado [m]
    r_estacionario_th: float = 0.0         # ruído angular quando parado [rad]

    # Ruído da câmera fixa superior [m, m, rad]
    sigma_cam_xy_m: float = 0.015
    sigma_cam_th_deg: float = 4.0

    # Proteção contra outliers e "robô sequestrado"
    usar_gating: bool = True
    mahalanobis_limiar: float = 5.0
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
    # Malha fechada contínua durante deslocamento (evita overshoot e deriva entre waypoints)
    usar_ekf: bool = True
    usar_camera_em_movimento: bool = True
    freq_cam_mov_hz: float = 4.0
    controlar_com_ekf: bool = True
    # Geofence / parada de emergência (impede cair da mesa, colidir ou fugir do alvo)
    usar_geofence: bool = True
    margem_emergencia_borda_m: float = 0.06
    margem_emergencia_obs_m: float = 0.03
    max_afastamento_alvo_m: float = 0.35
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
        offset_centro_m: float = 0.0,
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

    def capturar_mesa_retificada(self, descartar_frames: Optional[int] = None) -> Optional[np.ndarray]:
        """Captura um frame atual da câmera e devolve a imagem BGR da mesa retificada."""
        if self._cap is None or not self._cap.isOpened():
            self.abrir()

        n_drop = self.descartar_frames if descartar_frames is None else max(0, int(descartar_frames))
        for _ in range(n_drop):
            self._cap.grab()

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        img = frame
        if self.usar_undistort and os.path.exists(self.cam_calib_path):
            img = gm.corrigir_distorcao(img, self.cam_calib_path)
        alt_img, larg_img = img.shape[:2]
        cfg_frame, cantos, _ = self._preparar_geometria(larg_img, alt_img)
        mesa_ret = gm.retificar_mesa(img, cantos, cfg_frame)
        self.ultima_mesa_retificada = mesa_ret
        return mesa_ret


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
# 4. CONTROLADORES CINEMÁTICOS RV (RF_posicao_rv / RF_postura_rv) E LINK RF
# ==============================================================================
@dataclass
class ControladorRVConfig:
    """Parâmetros dos controladores cinemáticos por Referência Variável (calibrados para evitar oscilação com latência RF)."""
    tipo: str = "posicao_rv"                    # "posicao_rv" | "postura_rv"
    k_l: float = rf_pos.K_l                     # 0.6
    k_th: float = 0.45                          # próximo ao 0.4 do professor (evita ciclo limite sob atraso de telemetria)
    delta_girar: float = 0.22                   # rad ≈ 12.6° — sai de GIRAR p/ ANDAR suavemente sem ficar caçando ângulo
    delta_regiar: float = rf_pos.DELTA_REGIAR   # 0.45 rad ≈ 25.8° — histerese ampla (igual RF_posicao_rv.py)
    v_max: float = 0.20                         # m/s seguro para mesa com obstáculos
    w_max: float = rf_pos.W_MAX                 # 1.0 rad/s (posicao_rv) / 0.7 (postura_rv)
    w_max_girar: float = 0.50                   # limita giro no lugar (~28°/s) p/ não ultrapassar o alvo sob atraso RF
    eps_p: float = rf_pos.EPS_P                 # 0.03 m
    eps_th_rad: float = rf_pos.EPS_TH           # pi/90 rad ≈ 2°
    ctrl_dt: float = rf_pos.CTRL_DT             # 0.05 s (20 Hz)
    odom_watchdog_s: float = 0.30               # para rápido (<P>) se a telemetria falhar


class ControladorPosicaoRV:
    """Controlador Cinemático de POSIÇÃO por Referência Variável (`RF_posicao_rv.py`).

    - Máquina de fases com histerese GIRAR <-> ANDAR (`DELTA_GIRAR`, `DELTA_REGIAR`).
    - Se `th_deg` for `None` (waypoints intermediários), converge só em posição (`Δl < eps_p`),
      sem girar para `0°`.
    - Se `th_deg` for informado, entra em fase `ALINHAR` até `|Δθ| < eps_th_rad`.
    """

    def __init__(self, cfg: Optional[ControladorRVConfig] = None):
        self.cfg = cfg or ControladorRVConfig(tipo="posicao_rv")
        self.wp: Optional[Tuple[float, float, Optional[float]]] = None
        self.fase: str = "INICIAL"
        self._em_alinhar: bool = False

    def set_target(self, wp: Optional[Tuple[float, float, Optional[float]]]) -> None:
        self.wp = None if wp is None else (float(wp[0]), float(wp[1]), None if wp[2] is None else float(wp[2]))
        self.fase = "INICIAL"
        self._em_alinhar = False

    def step(self, odom: OdomRV) -> Tuple[float, float, bool]:
        if self.wp is None:
            return 0.0, 0.0, True

        cfg = self.cfg
        xd, yd, wth_deg = self.wp
        th = math.radians(odom.th_deg)
        dx = xd - odom.x
        dy = yd - odom.y
        delta_l = math.hypot(dx, dy)

        if self._em_alinhar and delta_l > 2.0 * cfg.eps_p:
            self._em_alinhar = False
            self.fase = "INICIAL"

        if self._em_alinhar or delta_l < cfg.eps_p:
            self._em_alinhar = True
            if wth_deg is None:
                self.fase = "CONVERGIU"
                return 0.0, 0.0, True
            delta_th_f = rf_pos.normalize(math.radians(wth_deg) - th)
            if abs(delta_th_f) < cfg.eps_th_rad:
                self.fase = "CONVERGIU"
                return 0.0, 0.0, True
            self.fase = "ALINHAR"
            w_align = rf_pos.sat(cfg.k_th * delta_th_f, -cfg.w_max, cfg.w_max)
            return 0.0, w_align, False

        theta_d = math.atan2(dy, dx)
        delta_th = rf_pos.normalize(theta_d - th)

        if self.fase in ("INICIAL", "ALINHAR", "CONVERGIU"):
            self.fase = "GIRAR" if abs(delta_th) > cfg.delta_girar else "ANDAR"
        elif self.fase == "GIRAR":
            if abs(delta_th) < cfg.delta_girar:
                self.fase = "ANDAR"
        elif self.fase == "ANDAR":
            if abs(delta_th) > cfg.delta_regiar:
                self.fase = "GIRAR"

        if self.fase == "GIRAR":
            v = 0.0
            w_lim = min(cfg.w_max, cfg.w_max_girar)
            if abs(delta_th) < 0.30:
                w_lim = min(w_lim, 0.35)
            w = rf_pos.sat(cfg.k_th * delta_th, -w_lim, w_lim)
        else:
            c_ang = max(0.0, math.cos(delta_th))
            v = cfg.k_l * delta_l * c_ang
            w = rf_pos.sat(cfg.k_th * delta_th, -cfg.w_max, cfg.w_max)

        v = rf_pos.sat(v, -cfg.v_max, cfg.v_max)
        w = rf_pos.sat(w, -cfg.w_max, cfg.w_max)
        return v, w, False


class ControladorPosturaRV:
    """Controlador Cinemático de POSTURA por Referência Variável (`RF_postura_rv.py`, eqs. 43–58).

    - Quando `wth_deg` é fornecido, usa a referência móvel `θr = normalize(2φ - θd)` com histerese.
    - Quando `wth_deg` é `None` (waypoints intermediários sem orientação obrigatória), delega ao
      `ControladorPosicaoRV` para manter o trajeto direto sem arcos largos ou giro para `0°`.
    """

    def __init__(self, cfg: Optional[ControladorRVConfig] = None):
        self.cfg = cfg or ControladorRVConfig(tipo="postura_rv", v_max=0.4, w_max=0.7)
        self._pos_fallback = ControladorPosicaoRV(self.cfg)
        self.wp: Optional[Tuple[float, float, Optional[float]]] = None
        self.fase: str = "INICIAL"
        self._em_alinhar: bool = False

    def set_target(self, wp: Optional[Tuple[float, float, Optional[float]]]) -> None:
        self.wp = None if wp is None else (float(wp[0]), float(wp[1]), None if wp[2] is None else float(wp[2]))
        self.fase = "INICIAL"
        self._em_alinhar = False
        self._pos_fallback.set_target(self.wp)

    def step(self, odom: OdomRV) -> Tuple[float, float, bool]:
        if self.wp is None:
            return 0.0, 0.0, True

        xd, yd, wth_deg = self.wp
        if wth_deg is None:
            v, w, done = self._pos_fallback.step(odom)
            self.fase = self._pos_fallback.fase
            return v, w, done

        cfg = self.cfg
        th = math.radians(odom.th_deg)
        thd = math.radians(wth_deg)
        dx = xd - odom.x
        dy = yd - odom.y
        delta_l = math.hypot(dx, dy)

        if self._em_alinhar and delta_l > 2.0 * cfg.eps_p:
            self._em_alinhar = False
            self.fase = "INICIAL"

        if self._em_alinhar or delta_l < cfg.eps_p:
            self._em_alinhar = True
            delta_thd = rf_pos.normalize(thd - th)
            if abs(delta_thd) < cfg.eps_th_rad:
                self.fase = "CONVERGIU"
                return 0.0, 0.0, True
            self.fase = "ALINHAR"
            w = rf_pos.sat(cfg.k_th * delta_thd, -cfg.w_max, cfg.w_max)
            return 0.0, w, False

        phi = math.atan2(dy, dx)
        theta_r = rf_pos.normalize(2.0 * phi - thd)
        delta_th = rf_pos.normalize(theta_r - th)

        if self.fase in ("INICIAL", "ALINHAR", "CONVERGIU"):
            self.fase = "GIRAR" if abs(delta_th) > cfg.delta_girar else "ANDAR"
        elif self.fase == "GIRAR":
            if abs(delta_th) < cfg.delta_girar:
                self.fase = "ANDAR"
        elif self.fase == "ANDAR":
            if abs(delta_th) > cfg.delta_regiar:
                self.fase = "GIRAR"

        if self.fase == "GIRAR":
            v = 0.0
            w = cfg.k_th * delta_th
        else:
            v = cfg.k_l * delta_l
            w = cfg.k_th * delta_th

        v = rf_pos.sat(v, -cfg.v_max, cfg.v_max)
        w = rf_pos.sat(w, -cfg.w_max, cfg.w_max)
        return v, w, False


def criar_controlador_rv(cfg: ControladorRVConfig):
    if cfg.tipo == "postura_rv":
        return ControladorPosturaRV(cfg)
    return ControladorPosicaoRV(cfg)


class RFRobotLink:
    """Comunicação RF no novo protocolo do firmware (`RF_posicao_rv.py` / `RF_postura_rv.py`):

      TX: `<V,v,w>\\n` (clampado em ±0.5 m/s e ±3.0 rad/s, keepalive 10 Hz), `<P>\\n`, `<Z,x,y,th>\\n`
      RX: `<O,x,y,th,v,w>` (ou 6 campos com `t_ms`), `<OK>`, `<ERR>`, `BOOT`
    """

    def __init__(
        self,
        ser: Any,
        rx_q: "queue.Queue[str]",
        running: Optional[Dict[str, bool]] = None,
        rx_thread: Optional[Any] = None,
        close_fn: Optional[Callable[[], None]] = None,
        inverter_y: bool = False,
        y_max_m: float = 1.21,
        usar_keepalive: bool = False,
        keepalive_s: float = 0.10,
    ):
        self.ser = ser
        self.rx_q = rx_q
        self.running = running
        self.rx_thread = rx_thread
        self._close_fn = close_fn
        self.inverter_y = inverter_y
        self.y_max_m = float(y_max_m)
        self._fechado = False

        self._tx_lock = threading.Lock()
        self._ref_v = 0.0
        self._ref_w = 0.0
        self._ref_active = False
        self._keepalive_stop = threading.Event()
        self._keepalive_thread: Optional[threading.Thread] = None
        self.odom_count = 0
        self.odom_rejects = 0
        self.ultima_odom: Optional[OdomRV] = None

        if usar_keepalive:
            self._keepalive_thread = threading.Thread(
                target=self._keepalive_loop,
                args=(max(0.02, float(keepalive_s)),),
                name="rf-rv-keepalive",
                daemon=True,
            )
            self._keepalive_thread.start()

    @classmethod
    def conectar(
        cls,
        port: str = DEFAULT_RF_PORT,
        baud: int = DEFAULT_RF_BAUD,
        timeout: float = 0.1,
        inverter_y: bool = False,
        y_max_m: float = 1.21,
        usar_keepalive: bool = True,
    ) -> "RFRobotLink":
        ser = serial.Serial(port, int(baud), timeout=min(0.1, float(timeout)))
        time.sleep(0.3)
        ser.reset_input_buffer()
        ser.reset_output_buffer()

        rx_q: "queue.Queue[str]" = queue.Queue()
        running = {"v": True}

        def _reader_loop():
            while running["v"]:
                try:
                    raw = ser.readline()
                except serial.SerialException:
                    time.sleep(0.01)
                    continue
                if not raw:
                    continue
                line = raw.decode("ascii", errors="ignore").strip()
                if line:
                    rx_q.put(line)

        t = threading.Thread(target=_reader_loop, name="rf-rv-rx", daemon=True)
        t.start()

        return cls(
            ser=ser,
            rx_q=rx_q,
            running=running,
            rx_thread=t,
            inverter_y=inverter_y,
            y_max_m=y_max_m,
            usar_keepalive=usar_keepalive,
        )

    def _send_raw(self, texto: str) -> None:
        data = (texto + "\n").encode("ascii")
        with self._tx_lock:
            try:
                self.ser.write(data)
                self.ser.flush()
            except serial.SerialException:
                pass

    def _keepalive_loop(self, intervalo_s: float) -> None:
        while not self._keepalive_stop.is_set():
            if self._ref_active:
                self._send_raw(f"<V,{self._ref_v:.4f},{self._ref_w:.4f}>")
            self._keepalive_stop.wait(intervalo_s)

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

    def robo_para_mesa(self, odom: OdomRV) -> OdomRV:
        if not self.inverter_y:
            return odom
        return OdomRV(
            x=odom.x,
            y=self.y_max_m - odom.y,
            th_deg=-odom.th_deg,
            v=odom.v,
            w=-odom.w,
            t_ms=odom.t_ms,
        )

    def _limpar_fila(self) -> None:
        while True:
            try:
                self.rx_q.get_nowait()
            except queue.Empty:
                return

    @staticmethod
    def _parse_odom_line(line: str) -> Optional[OdomRV]:
        m = RX_ODOM_RV_RE.search(line)
        if not m:
            return None
        try:
            x, y, th, v, w, t_ms = m.groups()
            fx, fy, fth, fv, fw = float(x), float(y), float(th), float(v), float(w)
        except (ValueError, TypeError):
            return None
        if not all(math.isfinite(val) for val in (fx, fy, fth, fv, fw)):
            return None
        # Filtra frames obviamente corrompidos pela serial (ex.: x=7.0 mencionado em RF_postura_rv.py)
        if abs(fx) > 10.0 or abs(fy) > 10.0:
            return None
        return OdomRV(fx, fy, fth, fv, fw, int(t_ms) if t_ms is not None else 0)

    def aguardar_odometria(self, timeout_s: float = 2.0) -> bool:
        """Aguarda ao menos 1 pacote `<O,x,y,th,v,w>` confirmando o link RF ativo."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            try:
                line = self.rx_q.get(timeout=min(0.05, rem))
            except queue.Empty:
                continue
            odom = self._parse_odom_line(line)
            if odom is not None:
                self.rx_q.put(line)
                return True

    def handshake(self, retries: int = 10, per_try: float = 0.2) -> bool:
        """Compatibilidade: no novo firmware (sem `<E>`), valida o link aguardando `<O,...>`."""
        return self.aguardar_odometria(timeout_s=retries * per_try)

    def send_v(self, v_lin: float, v_ang: float) -> None:
        v_cmd = rf_pos.sat(float(v_lin), -rf_pos.LINK_V_MAX, rf_pos.LINK_V_MAX)
        w_raw = -float(v_ang) if self.inverter_y else float(v_ang)
        w_cmd = rf_pos.sat(w_raw, -rf_pos.LINK_W_MAX, rf_pos.LINK_W_MAX)
        self._ref_v = v_cmd
        self._ref_w = w_cmd
        self._ref_active = (abs(v_cmd) > 1e-6) or (abs(w_cmd) > 1e-6)
        self._send_raw(f"<V,{v_cmd:.4f},{w_cmd:.4f}>")

    def stop(self) -> Optional[str]:
        """Desativa keepalive e envia `<P>` (parada imediata do novo firmware)."""
        self._ref_v = 0.0
        self._ref_w = 0.0
        self._ref_active = False
        self._send_raw("<P>")
        return "<P>"

    def drain_odom(self) -> List[OdomRV]:
        """Lê TODOS os pacotes `<O,x,y,th,v,w>` pendentes em ordem (no referencial da mesa)."""
        pacotes: List[OdomRV] = []
        while True:
            try:
                line = self.rx_q.get_nowait()
            except queue.Empty:
                break
            if line.startswith("<O,"):
                odom = self._parse_odom_line(line)
                if odom is None:
                    self.odom_rejects += 1
                    continue
                self.odom_count += 1
                odom_mesa = self.robo_para_mesa(odom)
                self.ultima_odom = odom_mesa
                pacotes.append(odom_mesa)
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
        self._ref_active = False
        self._limpar_fila()
        xr, yr, thr = self.mesa_para_robo(x_m, y_m, th_deg)
        self._send_raw(f"<Z,{xr:.4f},{yr:.4f},{thr:.2f}>")

        # Aguarda o primeiro <O,...> pós-<Z> próximo à pose redefinida, ignorando pacotes stale
        confirmado = False
        ultimo_valido: Optional[OdomRV] = None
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
            xr_v, yr_v, thr_v = self.mesa_para_robo(ultimo_valido.x, ultimo_valido.y, ultimo_valido.th_deg)
            self.rx_q.put(
                f"<O,{xr_v:.4f},{yr_v:.4f},{thr_v:.2f},{ultimo_valido.v:.4f},{ultimo_valido.w:.4f}>"
            )
            return "<OK>"

        tracker.ressincronizar_odometria(x_m, y_m, th_deg)
        return None

    def fechar_com_seguranca(self) -> None:
        if self._fechado:
            return
        self._fechado = True
        try:
            self.stop()
            time.sleep(0.05)
        except Exception:
            pass
        self._keepalive_stop.set()
        if self.running is not None:
            self.running["v"] = False
        if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
            self._keepalive_thread.join(timeout=1.0)
        if self.rx_thread is not None and self.rx_thread.is_alive():
            self.rx_thread.join(timeout=1.0)
        if self._close_fn is not None:
            try:
                self._close_fn()
            except Exception:
                pass
        else:
            try:
                if getattr(self.ser, "is_open", True):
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

    def __init__(
        self,
        modo: str,
        log_dir: str = "logs",
        prefixo: Optional[str] = None,
        usar_ekf: bool = True,
    ):
        self.modo = modo
        self.usar_ekf = bool(usar_ekf)
        self.log_dir = log_dir if os.path.isabs(log_dir) else os.path.join(AQUI, log_dir)
        os.makedirs(self.log_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        sufixo = "" if self.usar_ekf else "_sem_ekf"
        self.prefixo = prefixo or f"{modo}{sufixo}_{ts}"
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
    ) -> Dict[str, str]:
        caminhos = {
            "mapa": os.path.join(self.log_dir, f"{self.prefixo}_mapa.png"),
            "erro_posicao": os.path.join(self.log_dir, f"{self.prefixo}_erro_posicao.png"),
            "erro_orientacao": os.path.join(self.log_dir, f"{self.prefixo}_erro_orientacao.png"),
        }
        try:
            self._plotar_matplotlib(
                caminhos, obstaculos, limites, waypoints, expandidos, trajetoria_real
            )
        except ImportError:
            self._plotar_opencv(
                caminhos, obstaculos, limites, waypoints, expandidos, trajetoria_real
            )
        return caminhos

    def _extrair_series(self) -> Dict[str, Any]:
        ts = np.array([r["t_s"] for r in self.registros], dtype=float)
        odo = np.array([[r["odo_x"], r["odo_y"], r["odo_th_deg"]] for r in self.registros], dtype=float)
        ekf = np.array([[r["ekf_x"], r["ekf_y"], r["ekf_th_deg"]] for r in self.registros], dtype=float)
        sig = np.array([[r["sigma_x"], r["sigma_y"], r["sigma_th_deg"]] for r in self.registros], dtype=float)
        cam_ok = [
            r for r in self.registros
            if r["cam_x"] is not None and r["evento"] in ("corr", "sequestro_recuperado", "cam_ref")
        ]
        cam_out = [r for r in self.registros if r["cam_x"] is not None and r["evento"] == "outlier"]
        return {"t": ts, "odo": odo, "ekf": ekf, "sig": sig, "cam_ok": cam_ok, "cam_out": cam_out}

    def _plotar_matplotlib(
        self,
        caminhos: Dict[str, str],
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

        # --- Figura 1: Mapa 2D da mesa e trajetórias ---
        fig1, ax = plt.subplots(figsize=(7.5, 4.2))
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
        ax.plot(s["odo"][:, 0], s["odo"][:, 1], color="tab:orange", lw=1.8, label="Odometria pura")
        if self.usar_ekf:
            ax.plot(s["ekf"][:, 0], s["ekf"][:, 1], "b-", lw=2.0, label="EKF")
        if s["cam_ok"]:
            cxy = np.array([[r["cam_x"], r["cam_y"]] for r in s["cam_ok"]])
            if self.usar_ekf:
                ax.plot(cxy[:, 0], cxy[:, 1], "g^", ms=5.5, label="Câmera (aceita)")
            else:
                ax.plot(cxy[:, 0], cxy[:, 1], "g-^", lw=1.6, ms=5.0, label="Câmera (trajetória real)")
        if s["cam_out"]:
            oxy = np.array([[r["cam_x"], r["cam_y"]] for r in s["cam_out"]])
            ax.plot(oxy[:, 0], oxy[:, 1], "mx", ms=8, label="Câmera (outlier)")

        if limites:
            ax.set_xlim(limites.get("x_min", 0.0), limites.get("x_max", 2.5))
            ax.set_ylim(limites.get("y_min", 0.0), limites.get("y_max", 1.21))
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8.5, framealpha=0.88)
        ax.set_xlabel("x [m]", fontsize=10)
        ax.set_ylabel("y [m]", fontsize=10)
        titulo_mapa = (
            f"Navegação EKF — modo: {self.modo}"
            if self.usar_ekf
            else f"Navegação sem EKF (odometria pura) — modo: {self.modo}"
        )
        ax.set_title(titulo_mapa, fontsize=11)
        ax.tick_params(labelsize=9)
        fig1.tight_layout()
        fig1.savefig(caminhos["mapa"], dpi=200, bbox_inches="tight")
        plt.close(fig1)

        # --- Figura 2: Erro de posição & incerteza sigma_xy ---
        fig2, ax2 = plt.subplots(figsize=(6.0, 3.8))
        if s["cam_ok"]:
            tc = [r["t_s"] for r in s["cam_ok"]]
            eo = [r["erro_pos_odo_m"] * 100.0 for r in s["cam_ok"]]
            ax2.plot(tc, eo, "-o", color="tab:orange", ms=4, lw=1.6, label="Erro Odometria [cm]")
            if self.usar_ekf:
                ee = [r["erro_pos_ekf_m"] * 100.0 for r in s["cam_ok"]]
                ax2.plot(tc, ee, "-s", color="b", ms=4, lw=1.6, label="Erro EKF [cm]")
        if self.usar_ekf:
            sig_xy_cm = np.hypot(s["sig"][:, 0], s["sig"][:, 1]) * 100.0
            ax2.plot(s["t"], sig_xy_cm, "b--", alpha=0.65, lw=1.4, label="σ_xy EKF [cm]")
            ax2.set_title("Erro de posição & incerteza σ_xy", fontsize=11)
            ax2.set_ylabel("Erro / σ_xy [cm]", fontsize=10)
        else:
            ax2.set_title("Erro de posição — Odometria pura (sem EKF)", fontsize=11)
            ax2.set_ylabel("Erro de posição [cm]", fontsize=10)
        ax2.set_xlabel("t [s]", fontsize=10)
        ax2.tick_params(labelsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best", fontsize=9, framealpha=0.88)
        fig2.tight_layout()
        fig2.savefig(caminhos["erro_posicao"], dpi=200, bbox_inches="tight")
        plt.close(fig2)

        # --- Figura 3: Erro angular & incerteza sigma_theta ---
        fig3, ax3 = plt.subplots(figsize=(6.0, 3.8))
        if s["cam_ok"]:
            tc = [r["t_s"] for r in s["cam_ok"]]
            eto = [r["erro_th_odo_deg"] for r in s["cam_ok"]]
            ax3.plot(tc, eto, "-o", color="tab:orange", ms=4, lw=1.6, label="Erro θ Odometria [°]")
            if self.usar_ekf:
                ete = [r["erro_th_ekf_deg"] for r in s["cam_ok"]]
                ax3.plot(tc, ete, "-s", color="b", ms=4, lw=1.6, label="Erro θ EKF [°]")
        if self.usar_ekf:
            ax3.plot(s["t"], s["sig"][:, 2], "b--", alpha=0.65, lw=1.4, label="σ_θ EKF [°]")
            ax3.set_title("Erro angular & incerteza σ_θ", fontsize=11)
            ax3.set_ylabel("Erro / σ_θ [°]", fontsize=10)
        else:
            ax3.set_title("Erro angular — Odometria pura (sem EKF)", fontsize=11)
            ax3.set_ylabel("Erro angular [°]", fontsize=10)
        ax3.set_xlabel("t [s]", fontsize=10)
        ax3.tick_params(labelsize=9)
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="best", fontsize=9, framealpha=0.88)
        fig3.tight_layout()
        fig3.savefig(caminhos["erro_orientacao"], dpi=200, bbox_inches="tight")
        plt.close(fig3)

    def _plotar_opencv(
        self,
        caminhos: Dict[str, str],
        obstaculos: Optional[List[np.ndarray]],
        limites: Optional[Dict[str, Any]],
        waypoints: Optional[Sequence[Tuple[float, float, Optional[float]]]],
        expandidos: Optional[List[np.ndarray]],
        trajetoria_real: Optional[np.ndarray],
    ) -> None:
        """Fallback OpenCV gerando 3 imagens separadas: mapa, erro de posição e erro angular."""
        if not self.registros:
            return
        s = self._extrair_series()

        # --- Figura 1: Mapa 2D da mesa ---
        W_map, H_map = 1100, 620
        img_map = np.full((H_map, W_map, 3), 250, dtype=np.uint8)

        map_x0, map_y0, map_w, map_h = 70, 58, 980, 470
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

        cv2.rectangle(img_map, (ox_px, oy_px), (ox_px + w_box, oy_px + h_box), (210, 210, 210), 1)
        gx = math.ceil(x_min * 2) / 2.0
        while gx <= x_max + 1e-6:
            p1 = m2px(np.array([[gx, y_min]]))[0]
            p2 = m2px(np.array([[gx, y_max]]))[0]
            cv2.line(img_map, tuple(p1), tuple(p2), (235, 235, 235), 1)
            cv2.putText(img_map, f"{gx:.1f}", (p1[0] - 12, oy_px + h_box + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
            gx += 0.5
        gy = math.ceil(y_min * 2) / 2.0
        while gy <= y_max + 1e-6:
            p1 = m2px(np.array([[x_min, gy]]))[0]
            p2 = m2px(np.array([[x_max, gy]]))[0]
            cv2.line(img_map, tuple(p1), tuple(p2), (235, 235, 235), 1)
            cv2.putText(img_map, f"{gy:.1f}", (ox_px - 40, p1[1] + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
            gy += 0.5

        if expandidos:
            for pol in expandidos:
                pts = m2px(pol)
                cv2.fillPoly(img_map, [pts], (230, 230, 245))
                cv2.polylines(img_map, [pts], True, (110, 110, 220), 1, cv2.LINE_AA)
        if obstaculos:
            for pol in obstaculos:
                pts = m2px(pol)
                cv2.fillPoly(img_map, [pts], (120, 120, 220))
                cv2.polylines(img_map, [pts], True, (40, 40, 140), 2, cv2.LINE_AA)
        contorno = limites_mesa.contorno_de_limites(limites) if limites else None
        if contorno is not None:
            cv2.polylines(img_map, [m2px(contorno)], True, (40, 40, 40), 2, cv2.LINE_AA)

        if waypoints and len(waypoints) >= 1:
            wpts = m2px(np.array([[w[0], w[1]] for w in waypoints], dtype=float))
            if len(wpts) >= 2:
                cv2.polylines(img_map, [wpts], False, (90, 90, 90), 1, cv2.LINE_AA)
            for p in wpts:
                cv2.circle(img_map, tuple(p), 5, (60, 60, 60), 1, cv2.LINE_AA)

        if trajetoria_real is not None and len(trajetoria_real) >= 2:
            cv2.polylines(img_map, [m2px(trajetoria_real[:, :2])], False, (40, 165, 40), 3, cv2.LINE_AA)
        if len(s["odo"]) >= 2:
            cv2.polylines(img_map, [m2px(s["odo"][:, :2])], False, (0, 140, 255), 2, cv2.LINE_AA)
        if self.usar_ekf and len(s["ekf"]) >= 2:
            cv2.polylines(img_map, [m2px(s["ekf"][:, :2])], False, (210, 70, 20), 2, cv2.LINE_AA)

        if not self.usar_ekf and len(s["cam_ok"]) >= 2:
            cam_pts = np.array([[r["cam_x"], r["cam_y"]] for r in s["cam_ok"]], dtype=float)
            cv2.polylines(img_map, [m2px(cam_pts)], False, (0, 150, 0), 2, cv2.LINE_AA)
        for r in s["cam_ok"]:
            p = m2px(np.array([[r["cam_x"], r["cam_y"]]]))[0]
            cv2.drawMarker(img_map, tuple(p), (0, 150, 0), cv2.MARKER_TRIANGLE_UP, 9, 2)
        for r in s["cam_out"]:
            p = m2px(np.array([[r["cam_x"], r["cam_y"]]]))[0]
            cv2.drawMarker(img_map, tuple(p), (180, 0, 180), cv2.MARKER_TILTED_CROSS, 10, 2)

        titulo_cv = (
            f"Navegacao EKF - modo: {self.modo} (x [m] vs y [m])"
            if self.usar_ekf
            else f"Navegacao sem EKF (odometria pura) - modo: {self.modo}"
        )
        cv2.putText(img_map, titulo_cv, (ox_px, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA)

        leg_y = oy_px + h_box + 56
        if self.usar_ekf:
            itens = [
                ((40, 165, 40), "Real (sim)"),
                ((0, 140, 255), "Odometria pura"),
                ((210, 70, 20), "EKF"),
                ((0, 150, 0), "Camera (aceita)"),
                ((180, 0, 180), "Camera (outlier)"),
                ((60, 60, 60), "Waypoints"),
            ]
        else:
            itens = [
                ((0, 140, 255), "Odometria pura"),
                ((0, 150, 0), "Camera (real)"),
                ((60, 60, 60), "Waypoints"),
            ]
        lx = ox_px
        for cor, rotulo in itens:
            cv2.line(img_map, (lx, leg_y - 5), (lx + 24, leg_y - 5), cor, 3)
            cv2.putText(img_map, rotulo, (lx + 30, leg_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
            lx += 160
        cv2.imwrite(caminhos["mapa"], img_map)

        # --- Figuras 2 e 3: Séries temporais independentes ---
        def salvar_serie_isolada(caminho_out: str, titulo: str, unidade: str, series) -> None:
            W_s, H_s = 860, 540
            canvas = np.full((H_s, W_s, 3), 250, dtype=np.uint8)
            x0, y0, pw, ph = 85, 62, 730, 410
            cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (200, 200, 200), 1)
            cv2.putText(canvas, titulo, (x0, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA)
            all_t = np.concatenate([t for t, _, _, _ in series if len(t) > 0]) if series else np.array([0.0, 1.0])
            all_y = np.concatenate([y for _, y, _, _ in series if len(y) > 0]) if series else np.array([0.0, 1.0])
            t_min = float(np.min(all_t)) if len(all_t) else 0.0
            t_max = max(t_min + 1e-3, float(np.max(all_t)) if len(all_t) else 1.0)
            y_lo = 0.0
            y_hi = max(1.0, float(np.max(all_y)) * 1.15) if len(all_y) else 1.0

            for k in range(5):
                frac = k / 4.0
                yy = int(round(y0 + ph - frac * ph))
                cv2.line(canvas, (x0, yy), (x0 + pw, yy), (236, 236, 236), 1)
                val = y_lo + frac * (y_hi - y_lo)
                cv2.putText(canvas, f"{val:.1f}", (x0 - 54, yy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 80, 80), 1, cv2.LINE_AA)

            for k in range(5):
                frac = k / 4.0
                xx = int(round(x0 + frac * pw))
                cv2.line(canvas, (xx, y0), (xx, y0 + ph), (236, 236, 236), 1)
                t_val = t_min + frac * (t_max - t_min)
                cv2.putText(canvas, f"{t_val:.1f}", (xx - 16, y0 + ph + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)

            ly = y0 + 24
            for t_arr, y_arr, cor, rot in series:
                if len(t_arr) >= 2:
                    pts = np.column_stack([
                        np.round(x0 + (t_arr - t_min) / (t_max - t_min) * pw).astype(np.int32),
                        np.round(y0 + ph - np.clip((y_arr - y_lo) / (y_hi - y_lo), 0.0, 1.0) * ph).astype(np.int32),
                    ])
                    cv2.polylines(canvas, [pts], False, cor, 2, cv2.LINE_AA)
                elif len(t_arr) == 1:
                    px = int(round(x0 + (t_arr[0] - t_min) / (t_max - t_min) * pw))
                    py = int(round(y0 + ph - np.clip((y_arr[0] - y_lo) / (y_hi - y_lo), 0.0, 1.0) * ph))
                    cv2.circle(canvas, (px, py), 5, cor, -1)
                cv2.line(canvas, (x0 + 12, ly - 5), (x0 + 36, ly - 5), cor, 3)
                cv2.putText(canvas, rot, (x0 + 44, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 30, 30), 1, cv2.LINE_AA)
                ly += 22

            cv2.putText(canvas, f"t [s] ({unidade})", (x0 + pw // 2 - 45, y0 + ph + 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 60, 60), 1, cv2.LINE_AA)
            cv2.imwrite(caminho_out, canvas)

        tc = np.array([r["t_s"] for r in s["cam_ok"]], dtype=float)
        eo = np.array([r["erro_pos_odo_m"] * 100.0 for r in s["cam_ok"]], dtype=float)
        ee = np.array([r["erro_pos_ekf_m"] * 100.0 for r in s["cam_ok"]], dtype=float)
        sig_xy = np.hypot(s["sig"][:, 0], s["sig"][:, 1]) * 100.0

        if self.usar_ekf:
            series_pos = [
                (tc, eo, (0, 140, 255), "Erro Odometria [cm]"),
                (tc, ee, (210, 70, 20), "Erro EKF [cm]"),
                (s["t"], sig_xy, (140, 140, 140), "sigma_xy EKF [cm]"),
            ]
            tit_pos = "Erro de posicao & sigma_xy [cm]"
        else:
            series_pos = [(tc, eo, (0, 140, 255), "Erro Odometria [cm]")]
            tit_pos = "Erro de posicao - Odometria pura [cm]"

        salvar_serie_isolada(caminhos["erro_posicao"], tit_pos, "cm", series_pos)

        eto = np.array([r["erro_th_odo_deg"] for r in s["cam_ok"]], dtype=float)
        ete = np.array([r["erro_th_ekf_deg"] for r in s["cam_ok"]], dtype=float)
        if self.usar_ekf:
            series_ori = [
                (tc, eto, (0, 140, 255), "Erro theta Odometria [deg]"),
                (tc, ete, (210, 70, 20), "Erro theta EKF [deg]"),
                (s["t"], s["sig"][:, 2], (140, 140, 140), "sigma_th EKF [deg]"),
            ]
            tit_ori = "Erro de orientacao & sigma_th [deg]"
        else:
            series_ori = [(tc, eto, (0, 140, 255), "Erro theta Odometria [deg]")]
            tit_ori = "Erro de orientacao - Odometria pura [deg]"

        salvar_serie_isolada(caminhos["erro_orientacao"], tit_ori, "deg", series_ori)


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
        # Experimento 3: arco suave dentro da área livre da mesa (testa candidatos sem colisão)
        r = min(0.28, comprimento_m / 2.0)
        candidatos_curva = []
        if x0 > 1.4 and y0 < 0.85:
            angulos = np.linspace(0.0, math.pi, max(4, n + 1))[1:]
            cx, cy = 1.32, 0.62
            rx, ry = max(0.35, min(0.52, abs(x0 - cx))), 0.36
            candidatos_curva.append([(float(cx + rx * math.cos(a)), float(cy + ry * math.sin(a))) for a in angulos])
        # Arco suave em S ou curva à direita/esquerda a partir de (x0, y0)
        ts = np.linspace(0.0, 1.0, max(4, n + 1))[1:]
        candidatos_curva.extend([
            # Curva suave avançando em +X com desvio suave em +Y e retorno
            [(float(x0 + comprimento_m * t), float(y0 + 0.14 * math.sin(math.pi * t))) for t in ts],
            # Curva suave avançando em +X com arco para baixo (-Y)
            [(float(x0 + comprimento_m * t), float(y0 - 0.14 * math.sin(math.pi * t))) for t in ts],
            # Semicírculo subindo para +Y
            [(float(x0 + r * math.sin(math.pi * t)), float(y0 + r * (1.0 - math.cos(math.pi * t)))) for t in ts],
            # Semicírculo descendo para -Y
            [(float(x0 + r * math.sin(math.pi * t)), float(y0 - r * (1.0 - math.cos(math.pi * t)))) for t in ts],
        ])
        escolhido = candidatos_curva[0]
        if obstaculos is not None and limites is not None:
            exp = gt.expandir_obstaculos(obstaculos, 0.10, limites)
            lim_c = gt.encolher_limites(limites, 0.10)
            for cand in candidatos_curva:
                pts = np.vstack([[x0, y0], cand])
                if verificar_colisoes_trajetoria(pts, exp, lim_c)["livre"]:
                    escolhido = cand
                    break
    else:
        raise ValueError(f"Tipo de trajetória fixa desconhecido: {tipo}")

    wps: List[Tuple[float, float, Optional[float]]] = []
    for i, (wx, wy) in enumerate(escolhido):
        eh_ultimo = i == (len(escolhido) - 1)
        wps.append((round(wx, 4), round(wy, 4), alvo_theta_final if eh_ultimo else None))
    return wps


# ==============================================================================
# 6B. SELEÇÃO INTERATIVA DE DESTINO POR CLIQUE NA IMAGEM RETIFICADA
# ==============================================================================
def pixel_para_metro_mesa(
    px: float,
    py: float,
    largura_px: int,
    altura_px: int,
    limites: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float]:
    """Converte pixel `(px, py)` da imagem retificada para metros `(x_m, y_m)`.

    Convenção cartesiana padrão da disciplina:
      - Origem `(0, 0)` no canto INFERIOR ESQUERDO da mesa;
      - Eixo `X+`: esquerda -> direita (`x_min` -> `x_max`);
      - Eixo `Y+`: baixo -> cima (`y_min` -> `y_max`).
    """
    lim = limites or {}
    x_min = float(lim.get("x_min", 0.0))
    x_max = float(lim.get("x_max", 2.50))
    y_min = float(lim.get("y_min", 0.0))
    y_max = float(lim.get("y_max", 1.21))
    x_m = x_min + (float(px) / max(1.0, float(largura_px))) * (x_max - x_min)
    y_m = y_min + ((float(altura_px) - float(py)) / max(1.0, float(altura_px))) * (y_max - y_min)
    return round(float(x_m), 4), round(float(y_m), 4)


def metro_para_pixel_mesa(
    x_m: float,
    y_m: float,
    largura_px: int,
    altura_px: int,
    limites: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    """Converte metros `(x_m, y_m)` (origem inferior esquerda, X+ dir, Y+ cima) para pixel `(px, py)`."""
    lim = limites or {}
    x_min = float(lim.get("x_min", 0.0))
    x_max = float(lim.get("x_max", 2.50))
    y_min = float(lim.get("y_min", 0.0))
    y_max = float(lim.get("y_max", 1.21))
    px = int(round((float(x_m) - x_min) / max(1e-6, x_max - x_min) * float(largura_px)))
    py = int(round(float(altura_px) - (float(y_m) - y_min) / max(1e-6, y_max - y_min) * float(altura_px)))
    return px, py


def _carregar_imagem_base_mesa(
    limites: Dict[str, Any],
    camera: Optional[Any] = None,
    imagem_mapa_path: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Obtém a imagem BGR retificada da mesa para clique interativo."""
    if imagem_mapa_path:
        p = imagem_mapa_path if os.path.isabs(imagem_mapa_path) or os.path.exists(imagem_mapa_path) else os.path.join(AQUI, imagem_mapa_path)
        img = cv2.imread(p)
        if img is not None:
            return img, f"imagem '{os.path.basename(p)}'"

    if camera is not None and hasattr(camera, "capturar_mesa_retificada"):
        try:
            mesa_live = camera.capturar_mesa_retificada()
            if mesa_live is not None and mesa_live.size > 0:
                return mesa_live.copy(), "câmera ao vivo (retificada)"
        except Exception:
            pass

    if camera is not None and getattr(camera, "ultima_mesa_retificada", None) is not None:
        return camera.ultima_mesa_retificada.copy(), "último frame da câmera"

    padrao_debug = os.path.join(AQUI, "mapa_debug_retificada.png")
    if os.path.exists(padrao_debug):
        img = cv2.imread(padrao_debug)
        if img is not None:
            return img, "mapa_debug_retificada.png"

    # Fallback: canvas sintético limpo na proporção exata da mesa
    x_span = max(0.5, float(limites.get("x_max", 2.50)) - float(limites.get("x_min", 0.0)))
    y_span = max(0.5, float(limites.get("y_max", 1.21)) - float(limites.get("y_min", 0.0)))
    ppm = 480.0
    w_px = int(round(x_span * ppm))
    h_px = int(round(y_span * ppm))
    canvas = np.full((h_px, w_px, 3), 235, dtype=np.uint8)
    return canvas, "mapa sintético (mapa_obstaculos.json)"


def selecionar_destino_interativo(
    pose_inicial: Tuple[float, float, float],
    obstaculos: List[np.ndarray],
    limites: Dict[str, Any],
    camera: Optional[Any] = None,
    imagem_mapa_path: Optional[str] = None,
    raio_robo: float = 0.07,
    margem: float = 0.04,
    passo_grid: float = 0.02,
    d0: float = 0.15,
    peso_rep: float = 5.0,
    max_pontos: int = gt.MAX_PONTOS_TRAJETORIA,
    suavizar: bool = True,
    multiplos: bool = False,
    prever_caminho: bool = True,
) -> List[Tuple[float, float, Optional[float]]]:
    """Abre janela OpenCV sobre a imagem retificada da mesa para clicar no(s) destino(s).

    Controles na janela:
      - Clique esquerdo simples        : marca destino `(x, y)` com orientação livre (`None`).
      - Clique esquerdo + arrastar     : marca `(x, y)` E orientação final `alvo_theta` (em graus).
      - ENTER ou ESPAÇO                : confirma destino(s) e inicia a navegação.
      - R ou BACKSPACE                 : limpa a seleção (ou desfaz último ponto em modo múltiplo).
      - ESC ou Q                       : cancela sem mover o robô.
    """
    img_raw, origem_desc = _carregar_imagem_base_mesa(limites, camera=camera, imagem_mapa_path=imagem_mapa_path)
    h_px, w_px = img_raw.shape[:2]

    raio = float(raio_robo) + float(margem)
    expandidos = gt.expandir_obstaculos(obstaculos, raio, limites)
    limites_c = gt.encolher_limites(limites, raio)

    def m2px_arr(pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=float).reshape(-1, 2)
        return np.array([metro_para_pixel_mesa(p[0], p[1], w_px, h_px, limites) for p in arr], dtype=np.int32)

    # Prepara camada base com grade, eixos X+/Y+, obstáculos, Minkowski e robô
    base = img_raw.copy()

    # Sombra translúcida da zona proibida (Minkowski) para ajudar no clique seguro
    overlay = base.copy()
    for pol in expandidos:
        cv2.fillPoly(overlay, [m2px_arr(pol)], (140, 140, 245))
    cv2.addWeighted(overlay, 0.28, base, 0.72, 0.0, base)
    for pol in expandidos:
        cv2.polylines(base, [m2px_arr(pol)], True, (60, 60, 230), 1, cv2.LINE_AA)
    for pol in obstaculos:
        cv2.polylines(base, [m2px_arr(pol)], True, (0, 210, 0), 2, cv2.LINE_AA)

    contorno = limites_mesa.contorno_de_limites(limites)
    if contorno is not None:
        cv2.polylines(base, [m2px_arr(contorno)], True, (220, 0, 220), 2, cv2.LINE_AA)

    # Grade métrica discreta a cada 0.25 m
    x_min = float(limites.get("x_min", 0.0))
    x_max = float(limites.get("x_max", 2.50))
    y_min = float(limites.get("y_min", 0.0))
    y_max = float(limites.get("y_max", 1.21))
    gx = math.ceil(x_min * 4) / 4.0
    while gx <= x_max + 1e-6:
        p1 = metro_para_pixel_mesa(gx, y_min, w_px, h_px, limites)
        p2 = metro_para_pixel_mesa(gx, y_max, w_px, h_px, limites)
        cv2.line(base, p1, p2, (200, 200, 200), 1)
        if abs((gx * 2) - round(gx * 2)) < 1e-6:
            cv2.putText(base, f"x={gx:.1f}", (max(4, p1[0] - 18), h_px - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(base, f"x={gx:.1f}", (max(4, p1[0] - 18), h_px - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        gx += 0.25

    gy = math.ceil(y_min * 4) / 4.0
    while gy <= y_max + 1e-6:
        p1 = metro_para_pixel_mesa(x_min, gy, w_px, h_px, limites)
        p2 = metro_para_pixel_mesa(x_max, gy, w_px, h_px, limites)
        cv2.line(base, p1, p2, (200, 200, 200), 1)
        if gy > y_min + 0.05 and abs((gy * 4) - round(gy * 4)) < 1e-6:
            cv2.putText(base, f"y={gy:.2f}", (6, max(16, p1[1] + 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(base, f"y={gy:.2f}", (6, max(16, p1[1] + 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        gy += 0.25

    # Eixos explícitos no canto inferior esquerdo: X+ (direita) e Y+ (cima)
    orig_px = (34, h_px - 34)
    cv2.arrowedLine(base, orig_px, (orig_px[0] + 95, orig_px[1]), (0, 0, 255), 3, tipLength=0.22)
    cv2.arrowedLine(base, orig_px, (orig_px[0], orig_px[1] - 95), (0, 220, 0), 3, tipLength=0.22)
    cv2.circle(base, orig_px, 5, (255, 255, 0), -1)
    cv2.putText(base, "X+ (dir)", (orig_px[0] + 100, orig_px[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(base, "Y+ (cima)", (orig_px[0] - 22, orig_px[1] - 102),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 0), 2, cv2.LINE_AA)
    cv2.putText(base, "(0,0)", (orig_px[0] - 28, orig_px[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

    # Pose atual do robô
    rx0, ry0, rth0 = pose_inicial
    robo_px = metro_para_pixel_mesa(rx0, ry0, w_px, h_px, limites)
    th0_rad = math.radians(rth0)
    ponta_robo = metro_para_pixel_mesa(
        rx0 + 0.14 * math.cos(th0_rad), ry0 + 0.14 * math.sin(th0_rad), w_px, h_px, limites
    )
    cv2.circle(base, robo_px, 10, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.arrowedLine(base, robo_px, ponta_robo, (0, 255, 255), 3, tipLength=0.28)
    cv2.putText(base, f"INICIO ({rx0:.2f}, {ry0:.2f}, {rth0:+.1f} deg)",
                (max(10, robo_px[0] - 60), max(22, robo_px[1] - 16)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2, cv2.LINE_AA)

    # Estado interativo
    estado: Dict[str, Any] = {
        "mouse_px": None,
        "mouse_m": None,
        "arrastando": False,
        "ponto_drag_px": None,
        "selecionados": [],   # List[Tuple[x_m, y_m, Optional[th_deg]]]
        "preview_caminho": None,
        "aviso": "",
        "valido": False,
    }

    def _ponto_seguro(xm: float, ym: float) -> Tuple[bool, str]:
        if not limites_mesa.ponto_dentro([xm, ym], limites):
            return False, "FORA DA MESA (fita preta)! Clique dentro da area livre."
        if not limites_mesa.ponto_dentro([xm, ym], limites_c):
            return False, "MUITO PERTO DA BORDA (margem de seguranca)! Clique mais para dentro."
        if any(gt.ponto_dentro_poligono(np.array([xm, ym]), o) for o in expandidos):
            return False, "PONTO EM OBSTACULO / ZONA DE MINKOWSKI! Clique em area livre."
        return True, ""

    def _atualizar_preview():
        estado["preview_caminho"] = None
        if not estado["selecionados"]:
            estado["valido"] = False
            return
        wx, wy, _ = estado["selecionados"][-1]
        ok_seg, msg_seg = _ponto_seguro(wx, wy)
        estado["aviso"] = msg_seg
        if not ok_seg:
            estado["valido"] = False
            return

        if prever_caminho and not multiplos:
            cam_p, ok_p, _, _ = planejar_caminho_mapa(
                [rx0, ry0], [wx, wy], obstaculos, limites,
                passo=passo_grid, d0=d0, peso_rep=peso_rep,
                raio_robo=raio_robo, margem=margem,
                max_pontos=max_pontos, suavizar=suavizar,
            )
            if ok_p and len(cam_p) >= 2:
                estado["preview_caminho"] = cam_p
                estado["valido"] = True
                estado["aviso"] = f"Rota livre: {len(cam_p) - 1} waypoint(s). Pressione ENTER/ESPACO para iniciar."
            else:
                estado["valido"] = False
                estado["aviso"] = "SEM CAMINHO LIVRE ATE ESSE PONTO! Escolha outro destino."
        else:
            estado["valido"] = True
            estado["aviso"] = f"{len(estado['selecionados'])} ponto(s) marcado(s). ENTER/ESPACO confirma."

    def _mouse_cb(event, x, y, flags, param):
        xm, ym = pixel_para_metro_mesa(x, y, w_px, h_px, limites)
        estado["mouse_px"] = (x, y)
        estado["mouse_m"] = (xm, ym)

        if event == cv2.EVENT_LBUTTONDOWN:
            estado["arrastando"] = True
            estado["ponto_drag_px"] = (x, y)
            if multiplos:
                estado["selecionados"].append((xm, ym, None))
            else:
                estado["selecionados"] = [(xm, ym, None)]
            _atualizar_preview()

        elif event == cv2.EVENT_MOUSEMOVE and estado["arrastando"] and estado["selecionados"]:
            x0p, y0p = estado["ponto_drag_px"]
            if math.hypot(x - x0p, y - y0p) >= 25.0:
                wx, wy, _ = estado["selecionados"][-1]
                # Convenção cartesiana: dx = x - x0p (dir+), dy_cart = -(y - y0p) (cima+)
                th_deg = round(math.degrees(math.atan2(-(y - y0p), x - x0p)), 1)
                estado["selecionados"][-1] = (wx, wy, th_deg)

        elif event == cv2.EVENT_LBUTTONUP and estado["arrastando"]:
            estado["arrastando"] = False

    titulo = "Selecione o DESTINO (Clique=XY | Arraste=Theta | ENTER=OK | R=Limpar | ESC=Cancelar)"
    print(f"\n[UI] Abrindo janela de seleção de destino sobre: {origem_desc}")
    print("     Clique esquerdo = destino (x, y) | Arraste = orientação final opcional")
    print("     ENTER/ESPAÇO = confirmar | R/BACKSPACE = limpar | ESC/Q = cancelar")

    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(titulo, min(1280, w_px), min(720, h_px))
    cv2.setMouseCallback(titulo, _mouse_cb)

    try:
        while True:
            tela = base.copy()

            # Preview do caminho A* planejado
            if estado["preview_caminho"] is not None:
                pts_cam = m2px_arr(estado["preview_caminho"])
                cv2.polylines(tela, [pts_cam], False, (255, 130, 0), 3, cv2.LINE_AA)
                for p in pts_cam[1:-1]:
                    cv2.circle(tela, tuple(p), 5, (255, 80, 0), -1, cv2.LINE_AA)

            # Desenha pontos selecionados
            if multiplos and len(estado["selecionados"]) >= 1:
                cadeia = [[rx0, ry0]] + [[w[0], w[1]] for w in estado["selecionados"]]
                cv2.polylines(tela, [m2px_arr(np.array(cadeia))], False, (255, 130, 0), 2, cv2.LINE_AA)

            for idx, (wx, wy, wth) in enumerate(estado["selecionados"], 1):
                p = metro_para_pixel_mesa(wx, wy, w_px, h_px, limites)
                cor = (0, 220, 0) if estado["valido"] else (0, 0, 255)
                cv2.drawMarker(tela, p, cor, cv2.MARKER_CROSS, 20, 3)
                cv2.circle(tela, p, 12, cor, 2, cv2.LINE_AA)
                rot = f"#{idx} ({wx:.2f}, {wy:.2f}" + (")" if wth is None else f", {wth:+.0f}deg)")
                cv2.putText(tela, rot, (min(w_px - 220, p[0] + 14), max(24, p[1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, cor, 2, cv2.LINE_AA)
                if wth is not None:
                    tr = math.radians(wth)
                    p2 = metro_para_pixel_mesa(wx + 0.16 * math.cos(tr), wy + 0.16 * math.sin(tr), w_px, h_px, limites)
                    cv2.arrowedLine(tela, p, p2, (255, 255, 0), 3, tipLength=0.28)

            # Cursor ao vivo
            if estado["mouse_px"] is not None and estado["mouse_m"] is not None:
                mx, my = estado["mouse_px"]
                xm, ym = estado["mouse_m"]
                cv2.line(tela, (mx - 10, my), (mx + 10, my), (255, 255, 255), 1)
                cv2.line(tela, (mx, my - 10), (mx, my + 10), (255, 255, 255), 1)
                cv2.rectangle(tela, (w_px - 265, 8), (w_px - 8, 36), (30, 30, 30), -1)
                cv2.putText(tela, f"Cursor: x={xm:.3f}m  y={ym:.3f}m", (w_px - 255, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

            # Barra de status superior
            msg = estado["aviso"] or "Clique no ponto de destino desejado sobre a mesa."
            cor_bg = (25, 110, 25) if estado["valido"] else ((25, 25, 150) if estado["aviso"] else (45, 45, 45))
            cv2.rectangle(tela, (8, 8), (min(w_px - 275, 820), 38), cor_bg, -1)
            cv2.putText(tela, msg, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(titulo, tela)
            tecla = cv2.waitKey(20) & 0xFF
            if tecla in (13, 32):  # ENTER ou ESPAÇO
                if estado["selecionados"] and estado["valido"]:
                    return list(estado["selecionados"])
                estado["aviso"] = "Selecione um ponto LIVRE antes de confirmar (ENTER/ESPACO)."
            elif tecla in (ord("r"), ord("R"), 8):  # R ou Backspace
                if multiplos and estado["selecionados"]:
                    estado["selecionados"].pop()
                else:
                    estado["selecionados"].clear()
                _atualizar_preview()
            elif tecla in (27, ord("q"), ord("Q")):
                raise KeyboardInterrupt("Seleção interativa de destino cancelada pelo usuário.")
    finally:
        cv2.destroyWindow(titulo)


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
    """Coordena o controlador cinemático RV (`RF_posicao_rv` / `RF_postura_rv`), o `EKFTracker`,
    a câmera fixa (`CameraTracker`) em malha fechada contínua e o geofence de emergência.
    """

    def __init__(
        self,
        robot: RFRobotLink,
        camera: Optional[Any],
        tracker: EKFTracker,
        logger: ExperimentLogger,
        nav_cfg: Optional[NavConfig] = None,
        ctrl_cfg: Optional[ControladorRVConfig] = None,
        obstaculos: Optional[List[np.ndarray]] = None,
        limites: Optional[Dict[str, Any]] = None,
    ):
        self.robot = robot
        self.camera = camera
        self.tracker = tracker
        self.logger = logger
        self.nav_cfg = nav_cfg or NavConfig()
        self.ctrl_cfg = ctrl_cfg or ControladorRVConfig()
        self.ctrl = criar_controlador_rv(self.ctrl_cfg)

        self.limites = limites
        self.obstaculos = obstaculos or []
        self._limites_emergencia: Optional[Dict[str, Any]] = None
        self._obs_emergencia: List[np.ndarray] = []
        self.motivo_emergencia: Optional[str] = None

        if self.nav_cfg.usar_geofence and limites:
            try:
                self._limites_emergencia = gt.encolher_limites(
                    limites, max(0.0, self.nav_cfg.margem_emergencia_borda_m)
                )
            except Exception:
                self._limites_emergencia = limites
            if self.obstaculos:
                try:
                    self._obs_emergencia = gt.expandir_obstaculos(
                        self.obstaculos, max(0.0, self.nav_cfg.margem_emergencia_obs_m), limites
                    )
                except Exception:
                    self._obs_emergencia = list(self.obstaculos)

    def _ler_camera_uma_vez(self, descartar_frames: Optional[int] = None) -> Optional[Tuple[float, float, float]]:
        if self.camera is None:
            return None
        if descartar_frames is not None:
            try:
                return self.camera.ler_pose(descartar_frames=descartar_frames)
            except TypeError:
                pass
        return self.camera.ler_pose()

    def _ler_camera_com_tentativas(self) -> Optional[Tuple[float, float, float]]:
        if self.camera is None:
            return None
        for k in range(max(1, self.nav_cfg.cam_tentativas)):
            pose = self._ler_camera_uma_vez()
            if pose is not None:
                return pose
            if k + 1 < self.nav_cfg.cam_tentativas and self.nav_cfg.cam_intervalo_s > 0:
                time.sleep(self.nav_cfg.cam_intervalo_s)
        return None

    def _consumir_odometria_pendente(
        self, wp_idx: int, tentativa: int, alvo_xy: Optional[Tuple[float, float]], registrar: bool = False
    ) -> Optional[OdomRV]:
        """Processa todos os pacotes `<O,x,y,th,v,w>` pendentes em ordem e retorna o mais recente."""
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

    def _verificar_geofence(
        self,
        ex: float,
        ey: float,
        estava_dentro_borda_segura: bool,
        estava_fora_obs: bool,
        dist_alvo: float,
        dist_min_alvo: float,
    ) -> Optional[str]:
        """Verifica se o robô violou limites da mesa, invadiu obstáculo ou está fugindo do alvo."""
        if not self.nav_cfg.usar_geofence:
            return None

        # 1. Saiu totalmente da fita preta ou cruzou a margem de emergência da borda
        if self.limites and not limites_mesa.ponto_dentro([ex, ey], self.limites):
            return f"borda_mesa ({ex:.3f}, {ey:.3f})"
        if (
            estava_dentro_borda_segura
            and self._limites_emergencia is not None
            and not limites_mesa.ponto_dentro([ex, ey], self._limites_emergencia)
        ):
            return f"margem_emergencia_borda ({ex:.3f}, {ey:.3f})"

        # 2. Invadiu área de obstáculo
        if estava_fora_obs and self._obs_emergencia:
            p = np.array([ex, ey], dtype=float)
            if any(gt.ponto_dentro_poligono(p, o) for o in self._obs_emergencia):
                return f"colisao_obstaculo ({ex:.3f}, {ey:.3f})"

        # 3. Fuga do alvo (ex.: orientação inicial invertida ou sinal de giro errado)
        if (
            self.nav_cfg.max_afastamento_alvo_m > 0
            and dist_alvo > (dist_min_alvo + self.nav_cfg.max_afastamento_alvo_m)
        ):
            return f"fuga_do_alvo (dist={dist_alvo:.2f}m, min={dist_min_alvo:.2f}m)"

        return None

    def ir_para_waypoint_aberto(
        self,
        wx: float,
        wy: float,
        wth_deg: Optional[float],
        wp_idx: int = 0,
        tentativa: int = 1,
        usar_cam_movimento: Optional[bool] = None,
    ) -> Tuple[bool, Optional[OdomRV], float]:
        """Executa o deslocamento até `(wx, wy, wth_deg)` usando o controlador RV (20 Hz),
        acumulando `ekf_pred` continuamente, corrigindo via câmera durante o trajeto
        (quando ativo) e aplicando geofence de parada de emergência.

        Retorna `(chegou, ultima_odom, duracao_s)`.
        """
        cfg = self.ctrl_cfg
        self.ctrl.set_target((wx, wy, wth_deg))
        t0 = time.monotonic()
        last_odom_t = t0
        last_cam_t = t0
        next_tick = time.perf_counter()
        ultima_odom: Optional[OdomRV] = getattr(self.robot, "ultima_odom", None)
        passo_log = 0

        cam_em_mov = (
            self.nav_cfg.usar_camera_em_movimento if usar_cam_movimento is None else bool(usar_cam_movimento)
        )
        periodo_cam = 1.0 / max(0.5, float(self.nav_cfg.freq_cam_mov_hz))

        ex0, ey0, _ = self.tracker.pose_ekf_deg()
        estava_dentro_borda_segura = bool(
            self._limites_emergencia is not None
            and limites_mesa.ponto_dentro([ex0, ey0], self._limites_emergencia)
        )
        estava_fora_obs = not any(
            gt.ponto_dentro_poligono(np.array([ex0, ey0], dtype=float), o) for o in self._obs_emergencia
        )
        dist_min_alvo = math.hypot(wx - ex0, wy - ey0)
        ultima_cam_xy: Optional[Tuple[float, float]] = None
        self.motivo_emergencia = None

        try:
            while (time.monotonic() - t0) < self.nav_cfg.timeout_wp_s:
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(next_tick - now)
                next_tick = max(next_tick + cfg.ctrl_dt, time.perf_counter())

                odom = self._consumir_odometria_pendente(
                    wp_idx=wp_idx,
                    tentativa=tentativa,
                    alvo_xy=(wx, wy),
                    registrar=(passo_log % 3 == 0),
                )
                passo_log += 1

                agora_m = time.monotonic()
                if odom is not None:
                    ultima_odom = odom
                    last_odom_t = agora_m
                elif (agora_m - last_odom_t) > cfg.odom_watchdog_s:
                    self.robot.stop()
                    continue
                elif ultima_odom is not None:
                    # Reusa a última odometria válida dentro da janela do watchdog
                    # (evita travar início de waypoint sem <Z> prévio, ex.: --sem-ekf / dropout)
                    odom = ultima_odom
                else:
                    continue

                # Leitura periódica da câmera durante o movimento:
                # - Com EKF ativo: aplica correção EKF contínua (evita overshoot e deriva)
                # - Sem EKF (--sem-ekf): registra câmera apenas como ground truth p/ gráficos de erro
                if cam_em_mov and self.camera is not None and (agora_m - last_cam_t) >= periodo_cam:
                    last_cam_t = agora_m
                    pose_cam = self._ler_camera_uma_vez(descartar_frames=1)
                    if pose_cam is not None:
                        ultima_cam_xy = (pose_cam[0], pose_cam[1])
                        if self.nav_cfg.usar_ekf:
                            # Durante giro no lugar (GIRAR), a telemetria <O,...> pode atrasar ~0.5-0.8s
                            # em relação à câmera real: se (x,y) da câmera concorda (<12cm), evita que
                            # sigma_th subestimado rejeite o ângulo real e cause oscilação esquerda-direita.
                            if (
                                getattr(self.ctrl, "fase", "") == "GIRAR"
                                and math.hypot(pose_cam[0] - self.tracker.mu[0], pose_cam[1] - self.tracker.mu[1]) < 0.12
                            ):
                                min_var_th = math.radians(15.0) ** 2
                                if self.tracker.sigma[2, 2] < min_var_th:
                                    self.tracker.sigma[2, 2] = min_var_th
                            res_mov = self.tracker.corrigir_camera(pose_cam)
                            self.logger.registrar(
                                self.tracker,
                                evento=res_mov.evento,
                                wp_idx=wp_idx,
                                tentativa=tentativa,
                                pose_cam=res_mov.pose_cam,
                                d_mahal=res_mov.d_mahal,
                                alvo_xy=(wx, wy),
                            )
                        else:
                            self.logger.registrar(
                                self.tracker,
                                evento="cam_ref",
                                wp_idx=wp_idx,
                                tentativa=tentativa,
                                pose_cam=pose_cam,
                                d_mahal=None,
                                alvo_xy=(wx, wy),
                            )

                # Pose usada para geofence: EKF quando ativo; no modo --sem-ekf usa câmera real (se lida)
                ex, ey, eth = self.tracker.pose_ekf_deg()
                if not self.nav_cfg.usar_ekf and ultima_cam_xy is not None:
                    gx_geo, gy_geo = ultima_cam_xy
                else:
                    gx_geo, gy_geo = ex, ey

                dist_atual = math.hypot(wx - gx_geo, wy - gy_geo)
                if dist_atual < dist_min_alvo:
                    dist_min_alvo = dist_atual

                if not estava_dentro_borda_segura and self._limites_emergencia is not None:
                    if limites_mesa.ponto_dentro([gx_geo, gy_geo], self._limites_emergencia):
                        estava_dentro_borda_segura = True

                motivo = self._verificar_geofence(
                    gx_geo, gy_geo, estava_dentro_borda_segura, estava_fora_obs, dist_atual, dist_min_alvo
                )
                if motivo is not None:
                    self.robot.stop()
                    self.motivo_emergencia = motivo
                    self.logger.registrar(
                        self.tracker,
                        evento=f"emergencia:{motivo.split(' ')[0]}",
                        wp_idx=wp_idx,
                        tentativa=tentativa,
                        alvo_xy=(wx, wy),
                    )
                    if self.nav_cfg.verbose:
                        print(f"  [EMERGÊNCIA] Parada imediata (<P>): {motivo}")
                    return False, ultima_odom, time.monotonic() - t0

                if self.nav_cfg.usar_ekf and self.nav_cfg.controlar_com_ekf and cam_em_mov:
                    pose_ctrl = OdomRV(ex, ey, eth, odom.v, odom.w, odom.t_ms)
                else:
                    pose_ctrl = odom

                v, w, done = self.ctrl.step(pose_ctrl)
                if done:
                    self.robot.stop()
                    return True, ultima_odom, time.monotonic() - t0

                self.robot.send_v(v, w)
        finally:
            self.robot.stop()
            self.ctrl.set_target(None)

        return False, ultima_odom, time.monotonic() - t0

    def estabilizar_e_corrigir_ekf(
        self,
        wp_idx: int,
        tentativa: int,
        alvo_xy: Optional[Tuple[float, float]],
        sincronizar_z: Optional[bool] = None,
    ) -> ResultadoCorrecao:
        """Para o robô (`<P>`), aguarda estabilização, lê câmera, aplica `ekf_corr`
        e sincroniza a pose interna do robô com `<Z, x_ekf, y_ekf, theta_ekf_deg>`.
        """
        self.robot.stop()

        # Aguarda estabilização mecânica ainda drenando odometria residual
        t_fim = time.monotonic() + max(0.0, self.nav_cfg.tempo_estabilizacao_s)
        while time.monotonic() < t_fim:
            self._consumir_odometria_pendente(wp_idx, tentativa, alvo_xy, registrar=False)
            time.sleep(min(0.01, max(0.0, t_fim - time.monotonic())))
        self._consumir_odometria_pendente(wp_idx, tentativa, alvo_xy, registrar=True)

        # Leitura da câmera fixa superior
        pose_cam = self._ler_camera_com_tentativas()
        if not self.nav_cfg.usar_ekf:
            evento = "cam_ref" if pose_cam is not None else "dropout"
            self.logger.registrar(
                self.tracker,
                evento=evento,
                wp_idx=wp_idx,
                tentativa=tentativa,
                pose_cam=pose_cam,
                d_mahal=None,
                alvo_xy=alvo_xy,
            )
            return ResultadoCorrecao(
                aceita=False,
                evento=evento,
                d_mahal=None,
                pose_cam=pose_cam,
                mu_antes=self.tracker.mu.copy(),
                mu_depois=self.tracker.mu.copy(),
                sigma_diag_sqrt=np.sqrt(np.maximum(np.diag(self.tracker.sigma), 0.0)),
            )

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

        max_tent = self.nav_cfg.max_tentativas_wp if self.nav_cfg.usar_ekf else 1
        for tentativa in range(1, max_tent + 1):
            chegou_ctrl, _, dur_s = self.ir_para_waypoint_aberto(
                wx, wy, wth_deg, wp_idx=wp_idx, tentativa=tentativa
            )
            if self.motivo_emergencia is not None:
                return {
                    "wp_idx": wp_idx,
                    "alvo": [wx, wy, wth_deg],
                    "alcancado": False,
                    "emergencia": self.motivo_emergencia,
                    "dist_final_m": round(
                        math.hypot(self.tracker.mu[0] - wx, self.tracker.mu[1] - wy), 5
                    ),
                    "tentativas": tentativas_info,
                }
            res = self.estabilizar_e_corrigir_ekf(
                wp_idx=wp_idx, tentativa=tentativa, alvo_xy=(wx, wy)
            )
            if self.nav_cfg.usar_ekf:
                x_est, y_est, th_est_deg = self.tracker.pose_ekf_deg()
            else:
                x_est, y_est, th_est_deg = self.tracker.pose_odo_pura_deg()
            dist_final = math.hypot(x_est - wx, y_est - wy)
            erro_th_alvo = (
                None if wth_deg is None else abs(rad_para_deg_norm(math.radians(th_est_deg - wth_deg)))
            )

            tentativas_info.append({
                "tentativa": tentativa,
                "chegou_ctrl": chegou_ctrl,
                "duracao_s": round(dur_s, 3),
                "evento_cam": res.evento,
                "d_mahal": None if res.d_mahal is None else round(res.d_mahal, 3),
                "pose_ekf": [round(x_est, 4), round(y_est, 4), round(th_est_deg, 2)],
                "pose_cam": None if res.pose_cam is None else [round(v, 4) for v in res.pose_cam],
                "dist_alvo_m": round(dist_final, 4),
            })

            if self.nav_cfg.verbose:
                th_str = "livre" if wth_deg is None else f"{wth_deg:.1f}°"
                if self.nav_cfg.usar_ekf:
                    print(
                        f"  [WP {wp_idx:2d} | tent {tentativa}/{max_tent}] "
                        f"alvo=({wx:.3f}, {wy:.3f}, {th_str}) | "
                        f"EKF=({x_est:.3f}, {y_est:.3f}, {th_est_deg:+.1f}°) | "
                        f"dist={dist_final*100:.2f} cm | cam={res.evento}"
                    )
                else:
                    cam_str = (
                        "None"
                        if res.pose_cam is None
                        else f"({res.pose_cam[0]:.3f}, {res.pose_cam[1]:.3f}, {res.pose_cam[2]:+.1f}°) "
                             f"| erro_real={math.hypot(res.pose_cam[0] - wx, res.pose_cam[1] - wy)*100:.2f} cm"
                    )
                    print(
                        f"  [WP {wp_idx:2d} | sem EKF] "
                        f"alvo=({wx:.3f}, {wy:.3f}, {th_str}) | "
                        f"Odo=({x_est:.3f}, {y_est:.3f}, {th_est_deg:+.1f}°) | "
                        f"Cam={cam_str}"
                    )

            if not self.nav_cfg.usar_ekf:
                alcancado = bool(chegou_ctrl)
                break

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
        """Executa toda a lista de waypoints em malha fechada (interrompe em caso de emergência)."""
        t0 = time.monotonic()
        resultados_wp = []
        emergencia_abortada = None
        for idx, (wx, wy, wth) in enumerate(waypoints, start=1):
            res_wp = self.executar_waypoint_malha_fechada(wx, wy, wth, wp_idx=idx)
            resultados_wp.append(res_wp)
            if res_wp.get("emergencia") is not None:
                emergencia_abortada = res_wp["emergencia"]
                break
        duracao_total = time.monotonic() - t0
        return {
            "duracao_total_s": round(duracao_total, 3),
            "waypoints_total": len(waypoints),
            "waypoints_alcancados": sum(1 for r in resultados_wp if r["alcancado"]),
            "emergencia": emergencia_abortada,
            "detalhes_waypoints": resultados_wp,
        }


# ==============================================================================
# 8. MÉTRICAS E RELATÓRIOS DOS 4 MODOS
# ==============================================================================
def calcular_metricas_logs(registros: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calcula métricas comparativas (Odometria Pura vs. EKF tendo a Câmera como referência)."""
    validos = [
        r for r in registros
        if r["cam_x"] is not None and r["evento"] in ("corr", "sequestro_recuperado", "cam_ref")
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
    ctrl_cfg: Optional[ControladorRVConfig] = None,
    obstaculos: Optional[List[np.ndarray]] = None,
    limites: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Executa o modo `--modo waypoint-unico`, comparando Odometria Pura vs. Câmera vs. EKF."""
    nav_cfg = nav_cfg or NavConfig()
    nav = NavegadorEKF(
        robot, camera, tracker, logger,
        nav_cfg=nav_cfg, ctrl_cfg=ctrl_cfg, obstaculos=obstaculos, limites=limites
    )

    t0 = time.monotonic()
    # 1º trecho em odometria aberta (com geofence ativo) para medir erro puro antes da correção EKF
    chegou_aberto, _, dur_aberto = nav.ir_para_waypoint_aberto(
        alvo_x, alvo_y, alvo_theta, wp_idx=1, tentativa=1, usar_cam_movimento=False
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

    # Opcional: correção física em malha fechada até dist <= tol (e orientação <= tol_th se pedida)
    if corrigir_fisicamente:
        def _precisa_corrigir(pose_deg: Tuple[float, float, float]) -> Tuple[float, Optional[float], bool]:
            d = math.hypot(pose_deg[0] - alvo_x, pose_deg[1] - alvo_y)
            eth = None if alvo_theta is None else abs(rad_para_deg_norm(math.radians(pose_deg[2] - alvo_theta)))
            ok_p = d <= nav_cfg.tol_m
            ok_t = (eth is None) or (eth <= nav_cfg.tol_th_deg)
            return d, eth, not (ok_p and ok_t)

        dist_atual, erro_th_atual, falta = _precisa_corrigir(pose_ekf_depois)
        tentativas_extra = 0
        while falta and tentativas_extra < max(0, nav_cfg.max_tentativas_wp - 1):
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
            dist_atual, erro_th_atual, falta = _precisa_corrigir(pose_ekf_depois)

        comparativo["correcao_fisica"] = {
            "tentativas_extras": tentativas_extra,
            "pose_ekf_final": [round(v, 4) for v in pose_ekf_depois],
            "pose_camera_final": None if pose_cam is None else [round(v, 4) for v in pose_cam],
            "erro_fisico_alvo_final_cm": (
                None if pose_cam is None else round(math.hypot(pose_cam[0] - alvo_x, pose_cam[1] - alvo_y) * 100.0, 3)
            ),
            "dist_ekf_alvo_final_cm": round(dist_atual * 100.0, 3),
            "erro_th_ekf_alvo_final_deg": None if erro_th_atual is None else round(erro_th_atual, 3),
            "dentro_tolerancia": not falta,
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
        robot.stop()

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
    elif (
        camera is not None
        and not getattr(args, "nao_atualizar_pose_camera", False)
        and (getattr(args, "atualizar_pose_camera", False) or isinstance(camera, CameraTracker))
    ):
        pose_cam_ini = camera.ler_pose()
        if pose_cam_ini is not None:
            x0, y0, th0_deg = pose_cam_ini
            if not args.silencioso:
                print(f"[CAM] Pose inicial lida pela câmera: ({x0:.3f}, {y0:.3f}, {th0_deg:+.1f}°)")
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

    usar_ekf = not getattr(args, "sem_ekf", False)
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
        sincronizar_z_apos_correcao=usar_ekf,
        usar_ekf=usar_ekf,
        controlar_com_ekf=usar_ekf,
        usar_camera_em_movimento=not getattr(args, "sem_camera_em_movimento", False),
        freq_cam_mov_hz=float(getattr(args, "freq_cam_mov", 4.0)),
        usar_geofence=not getattr(args, "sem_geofence", False),
        verbose=not args.silencioso,
    )
    tipo_ctrl = getattr(args, "controlador", "posicao_rv")
    v_max_padrao = 0.22 if tipo_ctrl == "postura_rv" else 0.20
    w_max_padrao = 0.7 if tipo_ctrl == "postura_rv" else rf_pos.W_MAX
    ctrl_cfg = ControladorRVConfig(
        tipo=tipo_ctrl,
        k_l=float(getattr(args, "k_l", rf_pos.K_l)),
        k_th=float(getattr(args, "k_th", 0.45)),
        eps_p=args.eps_pos,
        v_max=v_max_padrao if args.v_max is None else float(args.v_max),
        w_max=w_max_padrao if args.w_max is None else float(args.w_max),
        ctrl_dt=args.loop_dt,
    )

    tracker = EKFTracker(x0, y0, th0_deg, cfg=ekf_cfg)
    logger = ExperimentLogger(
        modo=args.modo, log_dir=args.log_dir, prefixo=args.prefixo_log, usar_ekf=usar_ekf
    )

    # 5. Planejamento / definição de waypoints conforme o modo
    waypoints: List[Tuple[float, float, Optional[float]]] = []
    expandidos: Optional[List[np.ndarray]] = None
    limites_c: Optional[Dict[str, Any]] = None
    info_planejamento: Dict[str, Any] = {}

    if args.modo == "navegar":
        if getattr(args, "clicar_destino", False) and not args.carregar_trajetoria:
            selecionados = selecionar_destino_interativo(
                (x0, y0, th0_deg),
                obstaculos,
                limites,
                camera=camera,
                imagem_mapa_path=getattr(args, "imagem_mapa", None),
                raio_robo=args.raio_robo,
                margem=args.margem,
                passo_grid=args.passo,
                d0=args.d0,
                peso_rep=args.peso_rep,
                max_pontos=args.max_pontos,
                suavizar=not args.sem_suavizar,
                multiplos=False,
                prever_caminho=True,
            )
            args.objetivo = [selecionados[0][0], selecionados[0][1]]
            if selecionados[0][2] is not None and args.alvo_theta is None:
                args.alvo_theta = selecionados[0][2]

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
        if getattr(args, "clicar_destino", False):
            selecionados = selecionar_destino_interativo(
                (x0, y0, th0_deg),
                obstaculos,
                limites,
                camera=camera,
                imagem_mapa_path=getattr(args, "imagem_mapa", None),
                raio_robo=args.raio_robo,
                margem=args.margem,
                multiplos=False,
                prever_caminho=False,
            )
            args.alvo = [selecionados[0][0], selecionados[0][1]]
            if selecionados[0][2] is not None and args.alvo_theta is None:
                args.alvo_theta = selecionados[0][2]
        if args.alvo is None:
            raise ValueError("Modo 'waypoint-unico' exige --alvo X Y ou --clicar-destino.")
        waypoints = [(float(args.alvo[0]), float(args.alvo[1]), args.alvo_theta)]

    elif args.modo == "trajetoria-fixa":
        if getattr(args, "clicar_destino", False):
            waypoints = selecionar_destino_interativo(
                (x0, y0, th0_deg),
                obstaculos,
                limites,
                camera=camera,
                imagem_mapa_path=getattr(args, "imagem_mapa", None),
                raio_robo=args.raio_robo,
                margem=args.margem,
                multiplos=True,
                prever_caminho=False,
            )
        elif args.waypoints_csv:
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
    resultado_modo: Dict[str, Any] = {"interrompido": False}
    try:
        if robot is None and precisa_robo:
            port = args.port
            if args.autodetect:
                port = autodetect_rf_port(port) or port
            robot = RFRobotLink.conectar(
                port=port,
                baud=args.baud,
                timeout=args.timeout_rf,
                inverter_y=args.inverter_y_robo,
                y_max_m=float(limites.get("y_max", 1.21)),
                usar_keepalive=True,
            )
            robot_proprio = True

        if robot is not None:
            ok_link = robot.aguardar_odometria(timeout_s=args.timeout_rf)
            if not ok_link and not args.silencioso:
                print("[AVISO] Nenhum frame <O,x,y,th,v,w> recebido no arranque; enviando <Z> mesmo assim.")
            robot.set_pose_e_sincronizar(tracker, x0, y0, th0_deg)

        logger.registrar(tracker, evento="inicializacao", wp_idx=0, tentativa=0)

        # 7. Execução do modo selecionado
        if args.modo in ("navegar", "trajetoria-fixa"):
            nav = NavegadorEKF(
                robot, camera, tracker, logger,
                nav_cfg=nav_cfg, ctrl_cfg=ctrl_cfg,
                obstaculos=obstaculos, limites=limites,
            )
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
                ctrl_cfg=ctrl_cfg,
                obstaculos=obstaculos,
                limites=limites,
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

    except KeyboardInterrupt:
        resultado_modo = {"interrompido": True, "motivo": "KeyboardInterrupt"}
        if not args.silencioso:
            print("\n[PARADA] Execução interrompida pelo usuário (Ctrl+C). Salvando logs...")
    finally:
        if robot is not None:
            try:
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
        "usar_ekf": bool(nav_cfg.usar_ekf),
        "controlador": ctrl_cfg.tipo,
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
    png_paths = logger.salvar_grafico(
        obstaculos=obstaculos,
        limites=limites,
        waypoints=waypoints,
        expandidos=expandidos,
        trajetoria_real=traj_real,
    )
    resumo["arquivos"] = {
        "csv": csv_path,
        "json": os.path.join(logger.log_dir, f"{logger.prefixo}_resumo.json"),
        "png_mapa": png_paths["mapa"],
        "png_erro_posicao": png_paths["erro_posicao"],
        "png_erro_orientacao": png_paths["erro_orientacao"],
    }
    json_path = logger.salvar_json(resumo)
    resumo["arquivos"]["json"] = json_path

    if not args.silencioso:
        print(
            f"\n[OK] Logs salvos:\n"
            f"  CSV           : {csv_path}\n"
            f"  JSON          : {json_path}\n"
            f"  PNG (mapa)    : {png_paths['mapa']}\n"
            f"  PNG (pos.)    : {png_paths['erro_posicao']}\n"
            f"  PNG (orient.) : {png_paths['erro_orientacao']}"
        )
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
    ap.add_argument("--clicar-destino", action="store_true",
                    help="Abre a imagem retificada da mesa para clicar no ponto de destino (e arrastar p/ theta).")
    ap.add_argument("--imagem-mapa", default=None,
                    help="Imagem retificada opcional de fundo para --clicar-destino (padrão: câmera ou mapa_debug_retificada.png).")
    ap.add_argument("--inicio", type=float, nargs=3, default=None, metavar=("X", "Y", "TH_DEG"),
                    help="Sobrescreve a pose inicial (x, y, theta_graus).")
    ap.add_argument("--atualizar-pose-camera", action="store_true",
                    help="Lê a pose inicial pela câmera fixa antes de planejar (automático com câmera física).")
    ap.add_argument("--nao-atualizar-pose-camera", action="store_true",
                    help="Mantém a pose inicial de mapa_obstaculos.json mesmo com câmera aberta.")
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
    ap.add_argument("--offset-centro", type=float, default=0.0, help="Offset marcador vermelho->centro [m] (padrão: 0.0).")
    ap.add_argument("--sem-camera", action="store_true", help="Executa sem câmera (apenas predição EKF).")

    # RF / Controle (novo protocolo RF_posicao_rv / RF_postura_rv: 115200 baud, 20 Hz)
    ap.add_argument(
        "--controlador",
        choices=["posicao_rv", "postura_rv"],
        default="posicao_rv",
        help="Controlador cinemático por Referência Variável (padrão: posicao_rv).",
    )
    ap.add_argument("--port", default=DEFAULT_RF_PORT, help=f"Porta serial do adaptador RF (padrão: {DEFAULT_RF_PORT}).")
    ap.add_argument("--baud", type=int, default=DEFAULT_RF_BAUD, help=f"Baudrate RF (padrão: {DEFAULT_RF_BAUD}).")
    ap.add_argument("--timeout-rf", type=float, default=DEFAULT_RF_TIMEOUT, help="Timeout de espera inicial de odometria [s].")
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
    ap.add_argument("--eps-pos", type=float, default=rf_pos.EPS_P,
                    help=f"Tolerância interna εp do controlador RV [m] (padrão: {rf_pos.EPS_P}).")
    ap.add_argument("--v-max", type=float, default=None,
                    help="Velocidade linear máxima [m/s] (padrão: 0.20 em posicao_rv, 0.22 em postura_rv).")
    ap.add_argument("--w-max", type=float, default=None,
                    help="Velocidade angular máxima [rad/s] (padrão: 1.0 em posicao_rv, 0.7 em postura_rv).")
    ap.add_argument("--k-l", type=float, default=rf_pos.K_l,
                    help=f"Ganho linear K_l do controlador RV (padrão: {rf_pos.K_l}).")
    ap.add_argument("--k-th", type=float, default=0.45,
                    help="Ganho angular K_th do controlador RV (padrão: 0.45).")
    ap.add_argument("--loop-dt", type=float, default=rf_pos.CTRL_DT,
                    help=f"Período do loop de controle [s] (padrão: {rf_pos.CTRL_DT} = 20 Hz).")
    ap.add_argument("--freq-cam-mov", type=float, default=4.0,
                    help="Frequência de correção EKF pela câmera durante o movimento [Hz] (padrão: 4.0).")
    ap.add_argument("--sem-camera-em-movimento", action="store_true",
                    help="Corrige pela câmera apenas nas paradas de waypoint (desativa malha contínua).")
    ap.add_argument("--sem-geofence", action="store_true",
                    help="Desativa parada de emergência por borda/obstáculo/fuga.")

    # EKF
    ap.add_argument(
        "--sem-ekf",
        action="store_true",
        help="Navega apenas por odometria pura (sem correção EKF nem <Z>), mantendo a câmera como referência p/ gráficos de erro.",
    )
    ap.add_argument("--sigma0-xy", type=float, default=0.05, help="Desvio padrão inicial xy [m].")
    ap.add_argument("--sigma0-th", type=float, default=8.0, help="Desvio padrão inicial theta [°].")
    ap.add_argument("--sigma-cam-xy", type=float, default=0.015, help="Desvio padrão da câmera xy [m].")
    ap.add_argument("--sigma-cam-th", type=float, default=4.0, help="Desvio padrão da câmera theta [°].")
    ap.add_argument("--mahalanobis", type=float, default=5.0,
                    help="Limiar de gating por distância de Mahalanobis (padrão: 5.0).")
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
