#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Suíte de testes simulados e auditoria de integração (TEC220 - Roteiro 3).

100% independente de hardware físico:
  - `MockRFDifferentialRobot`: simula o robô diferencial STM32 + adaptador RF
    (`<V,v,w>`, `<P>`, `<Z,x,y,th>`, `<T>`, `<E>`, stream `<O,x,y,th,v,w,t_ms>`)
    com erro de escala (±15%), viés angular sistemático, ruído de odometria,
    pacotes atrasados pós-`<Z>` e eventos de "robô sequestrado".
  - `MockCameraTracker`: simula a câmera fixa superior com ruído Gaussiano,
    dropouts (`None`), outliers absurdos e eventos determinísticos/estocásticos.

Execução:
    python testar_integracao.py
"""

import math
import os
import queue
import re
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

import gerar_mapa as gm
import gerar_trajetoria as gt
import kalman_filter as kf
import limites_mesa
import navegacao_ekf as nav
import pose_estimation as ps


AQUI = os.path.dirname(os.path.abspath(__file__))
MAPA_REAL = os.path.join(AQUI, "mapa_obstaculos.json")


# ==============================================================================
# 1. MOCKS DE HARDWARE (ROBÔ RF DIFERENCIAL + CÂMERA SUPERIOR)
# ==============================================================================
class MockRFDifferentialRobot:
    """Simula serial + adaptador RF + robô diferencial no novo protocolo RV (`<O,x,y,th,v,w>`)."""

    def __init__(
        self,
        x0: float,
        y0: float,
        th0_deg: float,
        dt_sim: float = 0.05,
        fator_escala_odo: float = 1.15,     # +15% na distância medida pela odometria
        vies_angular_rad_s: float = 0.06,   # deriva angular sistemática ao andar
        ruido_ds_frac: float = 0.02,
        ruido_dth_rad: float = 0.004,
        injetar_stale_apos_z: bool = False,
        formato_legado_6campos: bool = False,
        seed: int = 42,
    ):
        self.rng = np.random.default_rng(seed)
        self.dt_sim = float(dt_sim)
        self.fator_escala_odo = float(fator_escala_odo)
        self.vies_angular_rad_s = float(vies_angular_rad_s)
        self.ruido_ds_frac = float(ruido_ds_frac)
        self.ruido_dth_rad = float(ruido_dth_rad)
        self.injetar_stale_apos_z = bool(injetar_stale_apos_z)
        self.formato_legado_6campos = bool(formato_legado_6campos)

        # Estado físico real
        self.real = np.array([float(x0), float(y0), nav.deg_para_rad_norm(th0_deg)], dtype=float)
        # Odometria interna do MCU
        self.odo = self.real.copy()
        self.v = 0.0
        self.w = 0.0
        self.t_ms = 0
        self.step_count = 0

        self.rx_q: "queue.Queue[str]" = queue.Queue()
        self.hist_real: List[np.ndarray] = [self.real.copy()]
        self.hist_cmds: List[Tuple[float, float]] = []
        self.hist_z: List[Tuple[float, float, float]] = []
        self.parado_p = False
        self.fechado = False
        self.on_step_hook: Optional[Callable[["MockRFDifferentialRobot"], None]] = None

        self._emitir_odom()

    def _emitir_odom(self, pose: Optional[np.ndarray] = None) -> None:
        p = self.odo if pose is None else pose
        th_deg = nav.rad_para_deg_norm(p[2])
        if self.formato_legado_6campos:
            self.rx_q.put(
                f"<O,{p[0]:.4f},{p[1]:.4f},{th_deg:.2f},{self.v:.4f},{self.w:.4f},{self.t_ms}>"
            )
        else:
            # Novo protocolo (RF_posicao_rv.py / RF_postura_rv.py): 5 campos sem t_ms
            self.rx_q.put(
                f"<O,{p[0]:.4f},{p[1]:.4f},{th_deg:.2f},{self.v:.4f},{self.w:.4f}>"
            )

    def sequestrar(self, dx: float, dy: float, dth_deg: float = 0.0) -> None:
        """Desloca bruscamente o robô físico sem alterar a odometria interna."""
        self.real[0] += float(dx)
        self.real[1] += float(dy)
        self.real[2] = float(kf.norm_angle(self.real[2] + math.radians(dth_deg)))
        self.hist_real.append(self.real.copy())

    def write(self, data: bytes) -> int:
        txt = data.decode("ascii", errors="replace").strip()
        m = re.search(r"<([^>]*)>", txt)
        if not m:
            return len(data)
        body = m.group(1)

        if body == "E":
            if self.formato_legado_6campos:
                self.rx_q.put("<E,0,0,0,1>")
            else:
                self.rx_q.put("<ERR>")
        elif body == "P":
            self.v = 0.0
            self.w = 0.0
            self.parado_p = True
            self.rx_q.put("<OK>")
        elif body == "T":
            if self.formato_legado_6campos:
                self._emitir_odom()
            else:
                self.rx_q.put("<ERR>")
        elif body.startswith("Z,"):
            parts = body.split(",")
            nx, ny, nth_deg = float(parts[1]), float(parts[2]), float(parts[3])
            odo_antigo = self.odo.copy()
            self.hist_z.append((nx, ny, nth_deg))
            self.odo = np.array([nx, ny, nav.deg_para_rad_norm(nth_deg)], dtype=float)
            self.v = 0.0
            self.w = 0.0
            if self.injetar_stale_apos_z:
                # Simula pacote <O> antigo que chegou logo antes do <OK> e outro logo depois
                self._emitir_odom(pose=odo_antigo)
            self.rx_q.put("<OK>")
            if self.injetar_stale_apos_z:
                self._emitir_odom(pose=odo_antigo)
            self._emitir_odom(pose=self.odo)
        elif body.startswith("V,"):
            parts = body.split(",")
            v_cmd, w_cmd = float(parts[1]), float(parts[2])
            self.v, self.w = v_cmd, w_cmd
            self.hist_cmds.append((v_cmd, w_cmd))
            self._avancar(v_cmd, w_cmd)
        return len(data)

    def _avancar(self, v_cmd: float, w_cmd: float) -> None:
        dt = self.dt_sim
        self.t_ms += int(round(dt * 1000))
        self.step_count += 1

        ds_real = v_cmd * dt
        dth_real = w_cmd * dt
        if abs(v_cmd) > 1e-6 or abs(w_cmd) > 1e-6:
            th_m = self.real[2] + 0.5 * dth_real
            self.real[0] += ds_real * math.cos(th_m)
            self.real[1] += ds_real * math.sin(th_m)
            self.real[2] = float(kf.norm_angle(self.real[2] + dth_real))
            self.hist_real.append(self.real.copy())

            # Odometria interna com erro de escala + viés angular + ruído
            ds_odo = ds_real * (self.fator_escala_odo + float(self.rng.normal(0.0, self.ruido_ds_frac)))
            vies = self.vies_angular_rad_s * dt if abs(ds_real) > 1e-6 else 0.0
            dth_odo = dth_real + vies + float(self.rng.normal(0.0, self.ruido_dth_rad))
            th_om = self.odo[2] + 0.5 * dth_odo
            self.odo[0] += ds_odo * math.cos(th_om)
            self.odo[1] += ds_odo * math.sin(th_om)
            self.odo[2] = float(kf.norm_angle(self.odo[2] + dth_odo))

        if self.on_step_hook is not None:
            self.on_step_hook(self)

        self._emitir_odom()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.fechado = True

    def como_link(self, inverter_y: bool = False, y_max_m: float = 1.21) -> nav.RFRobotLink:
        return nav.RFRobotLink(
            ser=self,
            rx_q=self.rx_q,
            close_fn=self.close,
            inverter_y=inverter_y,
            y_max_m=y_max_m,
        )

    def trajetoria_real(self) -> np.ndarray:
        return np.asarray(self.hist_real, dtype=float)


class MockCameraTracker:
    """Simula `CameraTracker` com ruído, dropouts, outliers e roteiros determinísticos."""

    def __init__(
        self,
        sim_robot: MockRFDifferentialRobot,
        sigma_xy_m: float = 0.012,
        sigma_th_deg: float = 3.0,
        prob_dropout: float = 0.0,
        prob_outlier: float = 0.0,
        roteiro: Optional[Dict[int, str]] = None,  # chamada_idx -> "dropout" | "outlier"
        on_read_hook: Optional[Callable[[int, MockRFDifferentialRobot], None]] = None,
        seed: int = 123,
    ):
        self.sim = sim_robot
        self.sigma_xy_m = float(sigma_xy_m)
        self.sigma_th_deg = float(sigma_th_deg)
        self.prob_dropout = float(prob_dropout)
        self.prob_outlier = float(prob_outlier)
        self.roteiro = dict(roteiro or {})
        self.on_read_hook = on_read_hook
        self.rng = np.random.default_rng(seed)
        self.chamadas = 0
        self.n_outliers_injetados = 0
        self.n_dropouts_injetados = 0
        self.fechada = False

    def ler_pose(self) -> Optional[Tuple[float, float, float]]:
        self.chamadas += 1
        if self.on_read_hook is not None:
            self.on_read_hook(self.chamadas, self.sim)

        acao = self.roteiro.get(self.chamadas)
        if acao == "dropout" or (acao is None and self.rng.random() < self.prob_dropout):
            self.n_dropouts_injetados += 1
            return None

        x = float(self.sim.real[0] + self.rng.normal(0.0, self.sigma_xy_m))
        y = float(self.sim.real[1] + self.rng.normal(0.0, self.sigma_xy_m))
        th = nav.rad_para_deg_norm(
            self.sim.real[2] + math.radians(float(self.rng.normal(0.0, self.sigma_th_deg)))
        )

        if acao == "outlier" or (acao is None and self.rng.random() < self.prob_outlier):
            self.n_outliers_injetados += 1
            # Outlier absurdo fora da incerteza esperada
            sx = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.35, 0.55))
            sy = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.25, 0.45))
            return (x + sx, y + sy, nav.rad_para_deg_norm(math.radians(th + 95.0)))

        return (x, y, th)

    def fechar(self) -> None:
        self.fechada = True


# ==============================================================================
# 2. UTILITÁRIOS DE TESTE E MÉTRICAS CONTRA VERDADE REAL
# ==============================================================================
def args_padrao_sim(log_dir: str, modo: str, prefixo: str, **overrides):
    ap = nav.criar_parser()
    args = ap.parse_args([
        "--modo", modo,
        "--mapa", MAPA_REAL,
        "--log-dir", log_dir,
        "--prefixo-log", prefixo,
        "--tempo-estabilizacao", "0.0",
        "--cam-intervalo", "0.0",
        "--loop-dt", "0.0005",
        "--silencioso",
    ])
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def calcular_rmse_contra_real(sim: MockRFDifferentialRobot, resumo: Dict[str, Any]) -> Dict[str, float]:
    """Calcula erro final contra a pose física verdadeira do simulador."""
    real_f = sim.real
    ekf_f = resumo["pose_ekf_final"]
    odo_f = resumo["pose_odo_pura_final"]
    return {
        "erro_final_pos_odo_cm": math.hypot(odo_f[0] - real_f[0], odo_f[1] - real_f[1]) * 100.0,
        "erro_final_pos_ekf_cm": math.hypot(ekf_f[0] - real_f[0], ekf_f[1] - real_f[1]) * 100.0,
        "erro_final_th_odo_deg": abs(nav.rad_para_deg_norm(math.radians(odo_f[2]) - real_f[2])),
        "erro_final_th_ekf_deg": abs(nav.rad_para_deg_norm(math.radians(ekf_f[2]) - real_f[2])),
    }


# ==============================================================================
# 3. CASOS DE TESTE
# ==============================================================================
class AuditoriaRunner:
    def __init__(self):
        self.resultados: List[Tuple[str, bool, str]] = []
        self.tabela_metricas: List[Dict[str, Any]] = []

    def check(self, nome: str, cond: bool, detalhe: str = "") -> None:
        self.resultados.append((nome, bool(cond), detalhe))
        status = "OK" if cond else "FALHOU"
        print(f"  [{status:6s}] {nome}" + (f" -> {detalhe}" if detalhe else ""))

    def resumo_final(self) -> bool:
        total = len(self.resultados)
        passou = sum(1 for _, ok, _ in self.resultados if ok)
        print("\n" + "=" * 78)
        print(f"RESUMO DA AUDITORIA: {passou}/{total} verificações aprovadas")
        if self.tabela_metricas:
            print("\nCOMPARATIVO DE MÉTRICAS SIMULADAS (Odometria Pura vs. EKF):")
            print(
                f"  {'Cenário':31s} | {'RMSE Pos Odo':>12s} | {'RMSE Pos EKF':>12s} | "
                f"{'RMSE θ Odo':>10s} | {'RMSE θ EKF':>10s} | {'ErrReal Odo/EKF':>17s} | {'Col':>3s}"
            )
            print("  " + "-" * 112)
            for m in self.tabela_metricas:
                print(
                    f"  {m['cenario']:31s} | {m['rmse_pos_odo_cm']:9.2f} cm | {m['rmse_pos_ekf_cm']:9.2f} cm | "
                    f"{m['rmse_th_odo_deg']:8.2f}° | {m['rmse_th_ekf_deg']:8.2f}° | "
                    f"{m['real_odo_cm']:6.2f} / {m['real_ekf_cm']:5.2f} cm | {m['colisoes']:>3d}"
                )
        print("=" * 78)
        return passou == total


def executar_auditoria() -> bool:
    aud = AuditoriaRunner()
    obstaculos, limites, robo_mapa = gt.carregar_mapa(MAPA_REAL)
    x0, y0, th0_deg = float(robo_mapa["x_m"]), float(robo_mapa["y_m"]), float(robo_mapa["theta_graus"])

    log_dir = os.path.join(AQUI, "logs", "testes_simulados")
    os.makedirs(log_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # TESTE 1: Controladores RV (posicao_rv/postura_rv), protocolo 5 campos, ±180° e CameraTracker
    # ------------------------------------------------------------------
    print("\n== [1/9] Controladores RV, protocolo 5 campos, ±180° e CameraTracker ==")

    # 1a. ControladorPosicaoRV com th_deg=None pula alinhamento final (sem girar para 0°)
    ctrl_pos = nav.ControladorPosicaoRV(nav.ControladorRVConfig(tipo="posicao_rv", eps_p=0.03))
    ctrl_pos.set_target((1.50, 0.90, None))
    v, w, done = ctrl_pos.step(nav.OdomRV(1.51, 0.905, -175.23, 0.0, 0.0))
    aud.check("ControladorPosicaoRV pula alinhamento quando th_deg=None (sem girar p/ 0°)",
              done and v == 0.0 and w == 0.0 and ctrl_pos.fase == "CONVERGIU",
              f"v={v}, w={w}, done={done}, fase={ctrl_pos.fase}")

    # 1b. ControladorPosicaoRV com th_deg=90.0 executa fase ALINHAR
    ctrl_pos.set_target((1.50, 0.90, 90.0))
    v2, w2, done2 = ctrl_pos.step(nav.OdomRV(1.51, 0.905, -175.23, 0.0, 0.0))
    aud.check("ControladorPosicaoRV executa fase ALINHAR quando th_deg é especificado",
              (not done2) and v2 == 0.0 and abs(w2) > 0.0 and ctrl_pos.fase == "ALINHAR",
              f"w={w2:.3f} rad/s, fase={ctrl_pos.fase}")

    # 1c. ControladorPosturaRV calcula referência móvel θr = normalize(2φ - θd)
    ctrl_post = nav.ControladorPosturaRV(nav.ControladorRVConfig(tipo="postura_rv", v_max=0.4, w_max=0.7))
    ctrl_post.set_target((1.0, 0.5, 90.0))
    vp, wp, donep = ctrl_post.step(nav.OdomRV(0.5, 0.5, 0.0, 0.0, 0.0))
    aud.check("ControladorPosturaRV usa referência móvel (θr=2φ-θd) quando th_deg é especificado",
              (not donep) and abs(wp) > 0.0, f"v={vp:.3f}, w={wp:.3f}, fase={ctrl_post.fase}")

    # 1d. Novo protocolo 5 campos <O,x,y,th,v,w>: aceita salto <Z> de (0,0) -> (1.83,0.62) e filtra frame corrompido
    sim_rv = MockRFDifferentialRobot(0.0, 0.0, 0.0, injetar_stale_apos_z=True)
    link_rv = sim_rv.como_link()
    tr_rv = nav.EKFTracker(1.8315, 0.6208, -175.23)
    resp_rv_z = link_rv.set_pose_e_sincronizar(tr_rv, 1.8315, 0.6208, -175.23)
    sim_rv.rx_q.put("<O,17.0000,0.5000,0.00,0.0000,0.0000>")  # frame corrompido (como x=7.0 / >10m)
    pacotes_rv = link_rv.drain_odom()
    aud.check("Novo protocolo 5 campos aceita <Z> da origem p/ mesa e rejeita frame corrompido",
              resp_rv_z == "<OK>" and len(pacotes_rv) == 1 and link_rv.odom_rejects == 1
              and abs(pacotes_rv[0].x - 1.8315) < 1e-3,
              f"resp={resp_rv_z}, validos={len(pacotes_rv)}, rejeitados={link_rv.odom_rejects}")

    # 1e. Regressão: pose_estimation.go() (legado) continua funcionando
    sim_go = MockRFDifferentialRobot(1.0, 0.5, -175.23, dt_sim=0.05, fator_escala_odo=1.0,
                                     vies_angular_rad_s=0.0, formato_legado_6campos=True)
    ok_go, msg_go = ps.go(sim_go, sim_go.rx_q, {"r": None}, 1.0, 0.5, None)
    aud.check("Regressão: pose_estimation.go() continua funcional sem quebrar script original",
              ok_go, f"ok={ok_go}, msg={msg_go}")

    # 1e. Travessia da descontinuidade ±180° partindo de -175.23°
    tr_ang = nav.EKFTracker(1.83, 0.62, -175.23)
    tr_ang.processar_odometria(1.82, 0.62, 174.77)  # girou -10° cruzando -180° -> +174.77°
    _, _, th_pred = tr_ang.pose_ekf_deg()
    res_wrap = tr_ang.corrigir_camera((1.82, 0.62, -179.0))
    _, _, th_corr = tr_ang.pose_ekf_deg()
    aud.check("EKF travessia ±180° (-175.23° -> +174.77° -> corr -179°)",
              res_wrap.aceita and abs(th_pred) > 170.0 and abs(th_corr) > 170.0,
              f"pred={th_pred:+.2f}°, corr={th_corr:+.2f}°, d_mahal={res_wrap.d_mahal:.2f}")

    # 1f. CameraTracker offline com calibração real + adaptação de resolução != 1280x720
    cam_off = nav.CameraTracker(
        camera=0,
        calib_mesa_path=os.path.join(AQUI, "calibracao_mesa.json"),
        cam_calib_path=os.path.join(AQUI, "calibracao_camera.npz"),
        abrir_ao_iniciar=False,
    )
    img_teste = cv2.imread(os.path.join(AQUI, "imagem_calibrar_teste.png"))
    pose_400 = cam_off.ler_pose_de_frame(img_teste)  # 400x225 != 1280x720
    img_640 = cv2.resize(img_teste, (640, 360))
    _ = cam_off.ler_pose_de_frame(img_640)
    aud.check("CameraTracker carrega .npz/.json e adapta resoluções (400x225 e 640x360)",
              (400, 225) in cam_off._cache_geom and (640, 360) in cam_off._cache_geom
              and cam_off.ultima_mesa_retificada is not None,
              f"pose_400={pose_400}, cache={list(cam_off._cache_geom.keys())}")

    # 1g. Convenção de eixos: X+ (esq -> dir), Y+ (baixo -> cima), origem inferior esquerda
    w_t, h_t = 1201, 581
    p_inf_esq = nav.pixel_para_metro_mesa(0, h_t, w_t, h_t, limites)
    p_inf_dir = nav.pixel_para_metro_mesa(w_t, h_t, w_t, h_t, limites)
    p_sup_esq = nav.pixel_para_metro_mesa(0, 0, w_t, h_t, limites)
    p_sup_dir = nav.pixel_para_metro_mesa(w_t, 0, w_t, h_t, limites)
    px_rt, py_rt = nav.metro_para_pixel_mesa(1.25, 0.605, w_t, h_t, limites)
    xm_rt, ym_rt = nav.pixel_para_metro_mesa(px_rt, py_rt, w_t, h_t, limites)
    aud.check("Convenção de eixos (X+ esq->dir, Y+ baixo->cima) em clique/imagem/mapa",
              limites.get("origem") == "inferior_esquerdo"
              and p_inf_esq == (0.0, 0.0)
              and p_inf_dir == (2.5, 0.0)
              and p_sup_esq == (0.0, 1.21)
              and p_sup_dir == (2.5, 1.21)
              and abs(xm_rt - 1.25) < 0.003 and abs(ym_rt - 0.605) < 0.003,
              f"inf_esq={p_inf_esq}, inf_dir={p_inf_dir}, sup_esq={p_sup_esq}, sup_dir={p_sup_dir}")

    # 1h. Orientação pelos círculos Amarelo (esquerda) + Vermelho (centro) imune a obstáculo preto
    #     e posição (x, y) invariante ao girar no próprio eixo (círculo vermelho = centro real)
    cfg_m = gm.ConfigMapa(pixels_por_metro=480.0, metros_por_pixel=1.0 / 480.0)
    ok_av = True
    max_err_av = 0.0
    xs_rot, ys_rot = [], []
    for ang_deg in (0, 30, 90, 135, 180, -135, -90, -30):
        img_s = np.full((581, 1200, 3), 160, dtype=np.uint8)
        cv2.rectangle(img_s, (620, 200), (780, 390), (15, 15, 15), -1)  # obstáculo preto colado
        # Vermelho FIXO no centro de rotação (500, 300); amarelo gira ao redor a 7cm à esquerda
        rx_s, ry_s = 500, 300
        th_s = math.radians(ang_deg)
        sep = 0.070 * cfg_m.pixels_por_metro
        yx_s = int(round(rx_s - sep * math.sin(th_s)))
        yy_s = int(round(ry_s - sep * math.cos(th_s)))
        cv2.circle(img_s, (yx_s, yy_s), 14, (30, 185, 195), -1)  # amarelo (lateral esquerda)
        cv2.circle(img_s, (rx_s, ry_s), 13, (40, 35, 175), -1)   # vermelho (centro do robô)
        dados_s, _ = gm.detectar_robo_hsv(img_s, cfg_m)
        if dados_s is None or dados_s.get("metodo_orientacao") != "amarelo_vermelho":
            ok_av = False
        else:
            xs_rot.append(dados_s["x_m"])
            ys_rot.append(dados_s["y_m"])
            e_deg = abs(nav.rad_para_deg_norm(math.radians(dados_s["theta_graus"] - ang_deg)))
            max_err_av = max(max_err_av, e_deg)
            if e_deg > 2.5:
                ok_av = False
    deriva_centro_cm = (max(xs_rot) - min(xs_rot) + max(ys_rot) - min(ys_rot)) * 100.0 if xs_rot else 999.0
    aud.check("Orientação Amarelo(esq)+Vermelho(centro) em 8 ângulos e centro fixo ao girar",
              ok_av and deriva_centro_cm < 1.0,
              f"erro_max={max_err_av:.2f}°, deriva_centro_giro={deriva_centro_cm:.2f}cm")

    # ------------------------------------------------------------------
    # TESTE 2: Sinal de delta_s (avanço vs ré) e sincronização <Z> sem saltos falsos
    # ------------------------------------------------------------------
    print("\n== [2/9] Sinal de delta_s (avanço/ré) e ressincronização <Z> ==")
    tr_sinal = nav.EKFTracker(1.0, 0.5, 0.0)
    ds_fwd, dth_fwd, ok_fwd = tr_sinal.processar_odometria(1.05, 0.50, 0.0)
    ds_rev, dth_rev, ok_rev = tr_sinal.processar_odometria(1.01, 0.50, 0.0)
    aud.check("delta_s preserva sinal em avanço (+0.05 m) e ré (-0.04 m)",
              ok_fwd and ok_rev and abs(ds_fwd - 0.05) < 1e-4 and abs(ds_rev + 0.04) < 1e-4,
              f"ds_fwd={ds_fwd:+.4f}, ds_rev={ds_rev:+.4f}")

    # Sincronização <Z> com pacote stale injetado na fila RF
    sim_z = MockRFDifferentialRobot(1.0, 0.5, -175.0, injetar_stale_apos_z=True)
    link_z = sim_z.como_link()
    tr_z = nav.EKFTracker(1.0, 0.5, -175.0)
    ekf_antes = tr_z.mu.copy()
    odo_antes = tr_z.odo_pura.copy()
    link_z.set_pose_e_sincronizar(tr_z, 1.45, 0.85, -160.0)
    # Consome o que sobrou e aplica pequeno passo real de 1 cm
    for o in link_z.drain_odom():
        tr_z.processar_odometria(o.x, o.y, o.th_deg)
    salto_ekf = float(np.linalg.norm(tr_z.mu[:2] - ekf_antes[:2]))
    salto_odo = float(np.linalg.norm(tr_z.odo_pura[:2] - odo_antes[:2]))
    aud.check("Ressincronização após <Z,x,y,th> com pacote stale gera ZERO salto falso",
              salto_ekf < 1e-6 and salto_odo < 1e-6,
              f"salto_ekf={salto_ekf:.6f} m, salto_odo={salto_odo:.6f} m")

    # Define objetivos livres no C-space atual (independente de onde os obstáculos estejam na mesa)
    exp_aud = gt.expandir_obstaculos(obstaculos, 0.13, limites)
    lim_c_aud = gt.encolher_limites(limites, 0.13)

    def _ponto_cspace_livre(pt):
        return (
            limites_mesa.ponto_dentro(pt, lim_c_aud)
            and not any(gt.ponto_dentro_poligono(np.array(pt, float), o) for o in exp_aud)
        )

    candidatos_nav = [[1.95, 0.90], [2.05, 0.85], [1.90, 0.95], [1.75, 0.95], [0.70, 0.60]] if x0 < 1.25 else [
        [0.70, 0.60], [0.60, 0.80], [0.80, 0.90]
    ]
    obj_nav = next((p for p in candidatos_nav if _ponto_cspace_livre(p)), candidatos_nav[0])
    alvo_wp1 = [0.75, 0.56] if x0 < 1.25 else [1.80, 0.98]
    alvo_post = [0.72, 0.62] if x0 < 1.25 else [1.68, 0.96]
    alvo_post_th = 15.0 if x0 < 1.25 else -170.0

    # ------------------------------------------------------------------
    # TESTE 3: Modo --modo navegar completo no mapa real (+15% escala + viés)
    # ------------------------------------------------------------------
    print("\n== [3/9] Modo --modo navegar (escala +15%, viés angular, mapa real) ==")
    sim_nav = MockRFDifferentialRobot(
        x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=1.15, vies_angular_rad_s=0.07, seed=10
    )
    cam_nav = MockCameraTracker(sim_nav, sigma_xy_m=0.012, sigma_th_deg=3.0, seed=11)
    traj_tmp = os.path.join(log_dir, "trajetoria_teste_nav.json")
    args_nav = args_padrao_sim(
        log_dir, "navegar", "sim_navegar_mais15",
        objetivo=obj_nav,
        salvar_trajetoria=traj_tmp,
        tol=0.05,
        max_tentativas_wp=3,
    )
    res_nav = nav.executar_missao(
        args_nav, robot=sim_nav.como_link(), camera=cam_nav, trajetoria_real_fn=sim_nav.trajetoria_real
    )

    col_plan = res_nav["planejamento"]["colisao_cspace"]["livre"] and res_nav["planejamento"]["colisao_real"]["livre"]
    col_exec = nav.verificar_colisoes_trajetoria(sim_nav.trajetoria_real()[:, :2], obstaculos, limites)
    # Verifica ausência de giro indevido para 0° nos waypoints intermediários (todos com th=None)
    wps_list = res_nav["waypoints"]
    giros_indevidos = sum(1 for w in wps_list[:-1] if w[2] is not None)

    m_nav = res_nav["metricas_comparativas"]
    erros_real_nav = calcular_rmse_contra_real(sim_nav, res_nav)
    dist_obj_real = math.hypot(sim_nav.real[0] - obj_nav[0], sim_nav.real[1] - obj_nav[1])

    aud.check("Rota planejada livre de colisões (C-space e mapa real) e <= 15 WPs",
              col_plan and len(wps_list) <= 15,
              f"wps={len(wps_list)}, col_plan_livre={col_plan}")
    aud.check("Trajetória física executada livre de colisões com obstáculos e contorno oval",
              col_exec["livre"], f"{col_exec}")
    aud.check("Waypoints intermediários com orientação livre (th=None, sem giro indevido para 0°)",
              giros_indevidos == 0,
              f"wps_interm_com_th={giros_indevidos}")
    aud.check("Objetivo final alcançado fisicamente e EKF supera Odometria Pura",
              dist_obj_real <= 0.065
              and m_nav["rmse_pos_ekf_cm"] < m_nav["rmse_pos_odo_cm"]
              and m_nav["rmse_th_ekf_deg"] < m_nav["rmse_th_odo_deg"],
              f"dist_real={dist_obj_real*100:.2f}cm | RMSE pos Odo={m_nav['rmse_pos_odo_cm']:.2f} vs EKF={m_nav['rmse_pos_ekf_cm']:.2f}cm")
    aud.check("Logs CSV, JSON e 3 gráficos PNG gerados com sucesso",
              all(os.path.exists(p) and os.path.getsize(p) > 0 for p in res_nav["arquivos"].values())
              and all(k in res_nav["arquivos"] for k in ("png_mapa", "png_erro_posicao", "png_erro_orientacao")),
              f"pngs={os.path.basename(res_nav['arquivos']['png_mapa'])}, "
              f"{os.path.basename(res_nav['arquivos']['png_erro_posicao'])}, "
              f"{os.path.basename(res_nav['arquivos']['png_erro_orientacao'])}")
    aud.tabela_metricas.append({
        "cenario": "navegar (+15% esc, viés)",
        "rmse_pos_odo_cm": m_nav["rmse_pos_odo_cm"],
        "rmse_pos_ekf_cm": m_nav["rmse_pos_ekf_cm"],
        "rmse_th_odo_deg": m_nav["rmse_th_odo_deg"],
        "rmse_th_ekf_deg": m_nav["rmse_th_ekf_deg"],
        "real_odo_cm": erros_real_nav["erro_final_pos_odo_cm"],
        "real_ekf_cm": erros_real_nav["erro_final_pos_ekf_cm"],
        "colisoes": col_exec["pontos_em_obstaculo"] + col_exec["pontos_fora_mesa"],
    })

    # Recarrega trajetória salva com --carregar-trajetoria (compatibilidade trajetoria.json)
    sim_load = MockRFDifferentialRobot(
        x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=0.85, vies_angular_rad_s=-0.06, seed=12
    )
    cam_load = MockCameraTracker(sim_load, sigma_xy_m=0.012, sigma_th_deg=3.0, seed=13)
    args_load = args_padrao_sim(
        log_dir, "navegar", "sim_navegar_menos15_carregada",
        carregar_trajetoria=traj_tmp,
        tol=0.05,
    )
    res_load = nav.executar_missao(
        args_load, robot=sim_load.como_link(), camera=cam_load, trajetoria_real_fn=sim_load.trajetoria_real
    )
    col_load = nav.verificar_colisoes_trajetoria(sim_load.trajetoria_real()[:, :2], obstaculos, limites)
    m_load = res_load["metricas_comparativas"]
    aud.check("Modo navegar (--carregar-trajetoria, escala -15%, viés negativo)",
              col_load["livre"] and res_load["resultado"]["waypoints_alcancados"] == len(res_load["waypoints"])
              and m_load["rmse_pos_ekf_cm"] < m_load["rmse_pos_odo_cm"],
              f"alc={res_load['resultado']['waypoints_alcancados']}/{len(res_load['waypoints'])}, "
              f"RMSE Odo={m_load['rmse_pos_odo_cm']:.2f} vs EKF={m_load['rmse_pos_ekf_cm']:.2f}cm")
    erros_real_load = calcular_rmse_contra_real(sim_load, res_load)
    aud.tabela_metricas.append({
        "cenario": "navegar (-15% esc, carregada)",
        "rmse_pos_odo_cm": m_load["rmse_pos_odo_cm"],
        "rmse_pos_ekf_cm": m_load["rmse_pos_ekf_cm"],
        "rmse_th_odo_deg": m_load["rmse_th_odo_deg"],
        "rmse_th_ekf_deg": m_load["rmse_th_ekf_deg"],
        "real_odo_cm": erros_real_load["erro_final_pos_odo_cm"],
        "real_ekf_cm": erros_real_load["erro_final_pos_ekf_cm"],
        "colisoes": col_load["pontos_em_obstaculo"] + col_load["pontos_fora_mesa"],
    })

    # ------------------------------------------------------------------
    # TESTE 4: Modo --modo waypoint-unico (posicao_rv E postura_rv com orientação final)
    # ------------------------------------------------------------------
    print("\n== [4/9] Modo --modo waypoint-unico (posicao_rv e postura_rv com orientação final) ==")
    sim_wp1 = MockRFDifferentialRobot(
        x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=1.15, vies_angular_rad_s=0.08, seed=20
    )
    cam_wp1 = MockCameraTracker(sim_wp1, sigma_xy_m=0.010, sigma_th_deg=2.5, seed=21)
    args_wp1 = args_padrao_sim(
        log_dir, "waypoint-unico", "sim_waypoint_unico",
        controlador="posicao_rv",
        alvo=alvo_wp1,
        corrigir_fisicamente=True,
        tol=0.04,
    )
    res_wp1 = nav.executar_missao(
        args_wp1, robot=sim_wp1.como_link(), camera=cam_wp1, trajetoria_real_fn=sim_wp1.trajetoria_real
    )
    r1 = res_wp1["resultado"]
    corr_fis = r1["correcao_fisica"]
    aud.check("waypoint-unico (posicao_rv) compara Odometria vs EKF e corrige fisicamente até <= tol",
              r1["erro_estimacao_pos_ekf_cm"] < r1["erro_estimacao_pos_odo_cm"]
              and corr_fis["dentro_tolerancia"]
              and corr_fis["erro_fisico_alvo_final_cm"] < r1["erro_fisico_alvo_antes_correcao_cm"],
              f"est Odo={r1['erro_estimacao_pos_odo_cm']:.2f}cm vs EKF={r1['erro_estimacao_pos_ekf_cm']:.2f}cm | "
              f"físico {r1['erro_fisico_alvo_antes_correcao_cm']:.2f}cm -> {corr_fis['erro_fisico_alvo_final_cm']:.2f}cm")

    # 4b. Controlador postura_rv com orientação final
    sim_post = MockRFDifferentialRobot(
        x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=1.12, vies_angular_rad_s=0.05, seed=25
    )
    cam_post = MockCameraTracker(sim_post, sigma_xy_m=0.010, sigma_th_deg=2.5, seed=26)
    args_post = args_padrao_sim(
        log_dir, "waypoint-unico", "sim_waypoint_postura_rv",
        controlador="postura_rv",
        alvo=alvo_post,
        alvo_theta=alvo_post_th,
        corrigir_fisicamente=True,
        tol=0.05,
    )
    res_post = nav.executar_missao(
        args_post, robot=sim_post.como_link(), camera=cam_post, trajetoria_real_fn=sim_post.trajetoria_real
    )
    dist_post_real = math.hypot(sim_post.real[0] - alvo_post[0], sim_post.real[1] - alvo_post[1])
    err_th_post_real = abs(nav.rad_para_deg_norm(sim_post.real[2] - math.radians(alvo_post_th)))
    corr_post = res_post["resultado"]["correcao_fisica"]
    m_post = res_post["metricas_comparativas"]
    aud.check(f"waypoint-unico (--controlador postura_rv) converge em posição E orientação ({alvo_post_th:+.0f}°)",
              corr_post["dentro_tolerancia"]
              and m_post["rmse_th_ekf_deg"] < m_post["rmse_th_odo_deg"]
              and dist_post_real <= 0.065 and err_th_post_real <= 13.0,
              f"EKF=({corr_post['dist_ekf_alvo_final_cm']:.2f}cm, {corr_post['erro_th_ekf_alvo_final_deg']:.2f}°) | "
              f"real=({dist_post_real*100:.2f}cm, {err_th_post_real:.2f}°) | "
              f"RMSE θ Odo={m_post['rmse_th_odo_deg']:.2f}° vs EKF={m_post['rmse_th_ekf_deg']:.2f}°")

    # ------------------------------------------------------------------
    # TESTE 5: Modo --modo trajetoria-fixa (Exp. 2 reta, Exp. 3 curva e CSV)
    # ------------------------------------------------------------------
    print("\n== [5/9] Modo --modo trajetoria-fixa (reta, curva e CSV) ==")
    for tipo, seed_t in (("reta", 30), ("curva", 40)):
        sim_tf = MockRFDifferentialRobot(
            x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=1.15, vies_angular_rad_s=0.06, seed=seed_t
        )
        cam_tf = MockCameraTracker(sim_tf, sigma_xy_m=0.012, sigma_th_deg=3.0, seed=seed_t + 1)
        args_tf = args_padrao_sim(log_dir, "trajetoria-fixa", f"sim_fixa_{tipo}", tipo=tipo, tol=0.05)
        res_tf = nav.executar_missao(
            args_tf, robot=sim_tf.como_link(), camera=cam_tf, trajetoria_real_fn=sim_tf.trajetoria_real
        )
        col_tf = nav.verificar_colisoes_trajetoria(sim_tf.trajetoria_real()[:, :2], obstaculos, limites)
        m_tf = res_tf["metricas_comparativas"]
        aud.check(f"trajetoria-fixa --tipo {tipo}: sem colisões e EKF melhor que odometria",
                  col_tf["livre"]
                  and res_tf["resultado"]["waypoints_alcancados"] == len(res_tf["waypoints"])
                  and m_tf["rmse_pos_ekf_cm"] < m_tf["rmse_pos_odo_cm"],
                  f"wps={res_tf['resultado']['waypoints_alcancados']}/{len(res_tf['waypoints'])}, "
                  f"RMSE Odo={m_tf['rmse_pos_odo_cm']:.2f} vs EKF={m_tf['rmse_pos_ekf_cm']:.2f}cm")
        erros_real_tf = calcular_rmse_contra_real(sim_tf, res_tf)
        aud.tabela_metricas.append({
            "cenario": f"trajetoria-fixa ({tipo})",
            "rmse_pos_odo_cm": m_tf["rmse_pos_odo_cm"],
            "rmse_pos_ekf_cm": m_tf["rmse_pos_ekf_cm"],
            "rmse_th_odo_deg": m_tf["rmse_th_odo_deg"],
            "rmse_th_ekf_deg": m_tf["rmse_th_ekf_deg"],
            "real_odo_cm": erros_real_tf["erro_final_pos_odo_cm"],
            "real_ekf_cm": erros_real_tf["erro_final_pos_ekf_cm"],
            "colisoes": col_tf["pontos_em_obstaculo"] + col_tf["pontos_fora_mesa"],
        })

    # Teste de carregamento de waypoints via CSV
    csv_wps = os.path.join(log_dir, "teste_wps.csv")
    with open(csv_wps, "w", encoding="utf-8") as f:
        f.write("# x,y,th\n1.82,0.85,none\n1.65,0.98,\n")
    wps_csv = nav.carregar_waypoints_csv(csv_wps, alvo_theta_final=-170.0)
    aud.check("carregar_waypoints_csv() suporta th omitido/none e alvo_theta_final",
              len(wps_csv) == 2 and wps_csv[0][2] is None and wps_csv[1][2] == -170.0,
              f"wps_csv={wps_csv}")

    # ------------------------------------------------------------------
    # TESTE 6: Modo --modo validar-ekf (Exp. 1: convergência de sigma + sequestro)
    # ------------------------------------------------------------------
    print("\n== [6/9] Modo --modo validar-ekf (convergência de sigma + robô sequestrado) ==")
    sim_val = MockRFDifferentialRobot(1.80, 0.60, -175.0, dt_sim=0.05, seed=50)

    def hook_sequestro_val(chamada: int, s: MockRFDifferentialRobot):
        if chamada == 14:
            # Sequestra o robô 30 cm em X, +15 cm em Y e +45°!
            s.sequestrar(-0.30, 0.15, 45.0)

    cam_val = MockCameraTracker(
        sim_val,
        sigma_xy_m=0.012,
        sigma_th_deg=2.5,
        roteiro={6: "outlier", 9: "dropout"},
        on_read_hook=hook_sequestro_val,
        seed=51,
    )
    args_val = args_padrao_sim(
        log_dir, "validar-ekf", "sim_validar_ekf",
        inicio=[1.92, 0.48, -155.0],  # estado inicial propositalmente errado
        sigma0_xy=0.15,
        sigma0_th=20.0,
        passos_validacao=25,
        intervalo_validacao=0.0,
        sem_robo=True,
    )
    res_val = nav.executar_missao(
        args_val, robot=None, camera=cam_val, trajetoria_real_fn=sim_val.trajetoria_real
    )
    rv = res_val["resultado"]
    err_pos_val = math.hypot(rv["pose_ekf_final"][0] - sim_val.real[0], rv["pose_ekf_final"][1] - sim_val.real[1]) * 100.0
    err_th_val = abs(nav.rad_para_deg_norm(math.radians(rv["pose_ekf_final"][2]) - sim_val.real[2]))
    aud.check("validar-ekf: convergência de sigma, rejeição de outlier/dropout e recuperação de sequestro (30 cm)",
              rv["convergiu"] and rv["n_outliers"] >= 1 and rv["n_dropouts"] >= 1
              and rv["n_sequestros_recuperados"] >= 1 and err_pos_val < 3.0 and err_th_val < 6.0,
              f"σ_x: {rv['sigma_inicial'][0]*100:.1f}->{rv['sigma_final'][0]*100:.2f}cm | "
              f"seq={rv['n_sequestros_recuperados']} | erro_final={err_pos_val:.2f}cm, {err_th_val:.2f}°")

    # ------------------------------------------------------------------
    # TESTE 7: Dropout sustentado da câmera (None) + Outliers absurdos durante navegação
    # ------------------------------------------------------------------
    print("\n== [7/9] Navegação sob dropout sustentado e outliers absurdos da câmera ==")
    sim_out = MockRFDifferentialRobot(
        x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=1.15, vies_angular_rad_s=0.06, seed=60
    )
    cam_out = MockCameraTracker(
        sim_out,
        sigma_xy_m=0.012,
        sigma_th_deg=3.0,
        # Chamada 1: outlier pontual; chamadas 3,4,5: dropout sustentado (esgota 3 tentativas);
        # chamadas 6 e 9: novos outliers absurdos
        roteiro={1: "outlier", 3: "dropout", 4: "dropout", 5: "dropout", 6: "outlier", 9: "outlier"},
        seed=61,
    )
    args_out = args_padrao_sim(
        log_dir, "navegar", "sim_navegar_outliers_dropout",
        objetivo=obj_nav,
        tol=0.05,
        max_tentativas_wp=3,
    )
    res_out = nav.executar_missao(
        args_out, robot=sim_out.como_link(), camera=cam_out, trajetoria_real_fn=sim_out.trajetoria_real
    )
    col_out = nav.verificar_colisoes_trajetoria(sim_out.trajetoria_real()[:, :2], obstaculos, limites)
    est_out = res_out["estatisticas_ekf"]
    m_out = res_out["metricas_comparativas"]
    dist_out_real = math.hypot(sim_out.real[0] - obj_nav[0], sim_out.real[1] - obj_nav[1])
    aud.check("Outliers absurdos rejeitados pelo gating e dropout sustentado tolerado sem colisão",
              col_out["livre"] and est_out["n_outliers_rejeitados"] >= 3
              and est_out["n_dropouts"] >= 1
              and dist_out_real <= 0.065
              and m_out["rmse_pos_ekf_cm"] < m_out["rmse_pos_odo_cm"],
              f"outliers_rej={est_out['n_outliers_rejeitados']}, dropouts={est_out['n_dropouts']}, "
              f"dist_real={dist_out_real*100:.2f}cm")
    erros_real_out = calcular_rmse_contra_real(sim_out, res_out)
    aud.tabela_metricas.append({
        "cenario": "navegar (outliers + dropout)",
        "rmse_pos_odo_cm": m_out["rmse_pos_odo_cm"],
        "rmse_pos_ekf_cm": m_out["rmse_pos_ekf_cm"],
        "rmse_th_odo_deg": m_out["rmse_th_odo_deg"],
        "rmse_th_ekf_deg": m_out["rmse_th_ekf_deg"],
        "real_odo_cm": erros_real_out["erro_final_pos_odo_cm"],
        "real_ekf_cm": erros_real_out["erro_final_pos_ekf_cm"],
        "colisoes": col_out["pontos_em_obstaculo"] + col_out["pontos_fora_mesa"],
    })

    # ------------------------------------------------------------------
    # TESTE 8: "Robô sequestrado" (deslocamento brusco de 30 cm) NO MEIO da navegação
    # ------------------------------------------------------------------
    print("\n== [8/9] Robô sequestrado (30 cm) no meio da navegação ==")
    sim_seq = MockRFDifferentialRobot(
        x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=1.10, vies_angular_rad_s=0.05, seed=70
    )
    sequestro_feito = {"done": False}
    dx_seq = -0.30 if x0 < 1.25 else +0.30

    def hook_sequestro_nav(chamada: int, s: MockRFDifferentialRobot):
        # Desloca 30 cm para trás no corredor livre no meio da missão
        if (not sequestro_feito["done"]) and chamada == 2:
            sequestro_feito["done"] = True
            s.sequestrar(dx_seq, 0.02, -25.0)

    cam_seq = MockCameraTracker(
        sim_seq, sigma_xy_m=0.012, sigma_th_deg=3.0, on_read_hook=hook_sequestro_nav, seed=71
    )
    args_seq = args_padrao_sim(
        log_dir, "navegar", "sim_navegar_sequestro_30cm",
        objetivo=obj_nav,
        tol=0.05,
        max_tentativas_wp=4,
    )
    res_seq = nav.executar_missao(
        args_seq, robot=sim_seq.como_link(), camera=cam_seq, trajetoria_real_fn=sim_seq.trajetoria_real
    )
    col_seq = nav.verificar_colisoes_trajetoria(sim_seq.trajetoria_real()[:, :2], obstaculos, limites)
    est_seq = res_seq["estatisticas_ekf"]
    m_seq = res_seq["metricas_comparativas"]
    dist_seq_real = math.hypot(sim_seq.real[0] - obj_nav[0], sim_seq.real[1] - obj_nav[1])
    aud.check("Sequestro de 30 cm no meio da execução recuperado, chegando ao objetivo sem colisão",
              sequestro_feito["done"] and est_seq["n_sequestros_recuperados"] >= 1
              and col_seq["livre"] and dist_seq_real <= 0.065,
              f"sequestros_rec={est_seq['n_sequestros_recuperados']}, dist_real={dist_seq_real*100:.2f}cm, "
              f"RMSE Odo={m_seq['rmse_pos_odo_cm']:.2f} vs EKF={m_seq['rmse_pos_ekf_cm']:.2f}cm")
    erros_real_seq = calcular_rmse_contra_real(sim_seq, res_seq)
    aud.tabela_metricas.append({
        "cenario": "navegar (sequestro 30 cm)",
        "rmse_pos_odo_cm": m_seq["rmse_pos_odo_cm"],
        "rmse_pos_ekf_cm": m_seq["rmse_pos_ekf_cm"],
        "rmse_th_odo_deg": m_seq["rmse_th_odo_deg"],
        "rmse_th_ekf_deg": m_seq["rmse_th_ekf_deg"],
        "real_odo_cm": erros_real_seq["erro_final_pos_odo_cm"],
        "real_ekf_cm": erros_real_seq["erro_final_pos_ekf_cm"],
        "colisoes": col_seq["pontos_em_obstaculo"] + col_seq["pontos_fora_mesa"],
    })

    # ------------------------------------------------------------------
    # TESTE 9: Auditoria de casos extremos no planejador e limites da mesa
    # ------------------------------------------------------------------
    print("\n== [9/9] Auditoria de casos extremos no planejador (limites/obstáculos) ==")
    # 9a. Objetivo fora da mesa (não pode clipar silenciosamente e dizer sucesso=True!)
    _, ok_fora, _, _ = nav.planejar_caminho_mapa([x0, y0], [3.50, 0.60], obstaculos, limites)
    aud.check("Planejador rejeita objetivo fora da mesa ([3.50, 0.60])", not ok_fora, f"ok={ok_fora}")

    # 9b. Objetivo dentro de obstáculo real (centro aproximado do obstáculo 2)
    obs2_centro = np.mean(obstaculos[1], axis=0)
    _, ok_obs, _, _ = nav.planejar_caminho_mapa([x0, y0], obs2_centro, obstaculos, limites)
    aud.check("Planejador rejeita objetivo dentro de obstáculo", not ok_obs, f"ok={ok_obs}")

    # 9c. Objetivo no canto arredondado fora do contorno oval da mesa (dentro do retângulo 2.5x1.21!)
    _, ok_canto, _, _ = nav.planejar_caminho_mapa([x0, y0], [0.05, 0.05], obstaculos, limites)
    aud.check("Planejador rejeita objetivo no canto fora do contorno oval da fita ([0.05, 0.05])",
              not ok_canto, f"ok={ok_canto}")

    # 9d. Múltiplos objetivos válidos pelo mapa real (todos livres de colisão e <= 15 WPs)
    pool_objs = [[1.95, 0.90], [1.75, 0.95], [0.65, 0.90], [1.30, 0.50], [0.75, 0.45], [2.10, 0.80]]
    objetivos_validos = [p for p in pool_objs if _ponto_cspace_livre(p)][:4]
    todos_ok = len(objetivos_validos) >= 3
    for obj in objetivos_validos:
        cam_p, ok_p, exp_p, lim_cp = nav.planejar_caminho_mapa([x0, y0], obj, obstaculos, limites)
        c1 = nav.verificar_colisoes_trajetoria(cam_p, exp_p, lim_cp)["livre"]
        c2 = nav.verificar_colisoes_trajetoria(cam_p, obstaculos, limites)["livre"]
        if not (ok_p and c1 and c2 and len(cam_p) <= gt.MAX_PONTOS_TRAJETORIA):
            todos_ok = False
    aud.check("Múltiplos objetivos válidos no mapa real geram rotas livres (C-space + real) e <= 15 WPs",
              todos_ok, f"testados={len(objetivos_validos)}")

    # ------------------------------------------------------------------
    # TESTE 10: Malha fechada contínua EKF+câmera durante movimento (escala extrema -40%) + Geofence
    # ------------------------------------------------------------------
    print("\n== [10/10] Malha contínua EKF+câmera (escala -40% = robô anda 1.67x) e Geofence ==")
    # 10a. Robô com odometria subestimando em 40% (fator=0.60 -> fisicamente anda 1.67x mais!)
    sim_ext = MockRFDifferentialRobot(
        x0, y0, th0_deg, dt_sim=0.05, fator_escala_odo=0.60, vies_angular_rad_s=-0.10, seed=90
    )
    cam_ext = MockCameraTracker(sim_ext, sigma_xy_m=0.012, sigma_th_deg=2.5, seed=91)
    args_ext = args_padrao_sim(
        log_dir, "navegar", "sim_malha_continua_escala_extrema",
        objetivo=obj_nav,
        freq_cam_mov=250.0,  # alta freq p/ acompanhar simulação acelerada (loop_dt=0.0005)
        tol=0.05,
        max_tentativas_wp=3,
    )
    res_ext = nav.executar_missao(
        args_ext, robot=sim_ext.como_link(), camera=cam_ext, trajetoria_real_fn=sim_ext.trajetoria_real
    )
    col_ext = nav.verificar_colisoes_trajetoria(sim_ext.trajetoria_real()[:, :2], obstaculos, limites)
    dist_ext_real = math.hypot(sim_ext.real[0] - obj_nav[0], sim_ext.real[1] - obj_nav[1])
    m_ext = res_ext["metricas_comparativas"]
    aud.check("Malha contínua EKF+câmera impede overshoot/colisão mesmo com erro de escala -40%",
              col_ext["livre"] and dist_ext_real <= 0.06 and res_ext["resultado"].get("emergencia") is None,
              f"dist_real={dist_ext_real*100:.2f}cm | RMSE Odo={m_ext['rmse_pos_odo_cm']:.2f} vs EKF={m_ext['rmse_pos_ekf_cm']:.2f}cm | col={col_ext['livre']}")

    # 10b. Geofence: robô desgovernado indo para fora da mesa é parado ANTES de cair
    sim_geo = MockRFDifferentialRobot(
        2.10, 0.60, 0.0, dt_sim=0.05, fator_escala_odo=1.0, vies_angular_rad_s=0.0, seed=95
    )
    cam_geo = MockCameraTracker(sim_geo, sigma_xy_m=0.005, sigma_th_deg=1.0, seed=96)
    args_geo = args_padrao_sim(
        log_dir, "waypoint-unico", "sim_geofence_borda",
        inicio=[2.10, 0.60, 0.0],
        alvo=[2.80, 0.60],  # propositalmente fora da mesa!
        freq_cam_mov=250.0,
        tol=0.05,
    )
    res_geo = nav.executar_missao(
        args_geo, robot=sim_geo.como_link(), camera=cam_geo, trajetoria_real_fn=sim_geo.trajetoria_real
    )
    ficou_na_mesa = limites_mesa.ponto_dentro(sim_geo.real[:2], limites)
    aud.check("Geofence aciona parada de emergência (<P>) ANTES de o robô cair da mesa",
              ficou_na_mesa and sim_geo.parado_p and (not res_geo["resultado"]["chegou_controlador_aberto"]),
              f"parou em x={sim_geo.real[0]:.3f}m (limite=2.50m), dentro_mesa={ficou_na_mesa}, cmd_P={sim_geo.parado_p}")

    return aud.resumo_final()


if __name__ == "__main__":
    sucesso = executar_auditoria()
    raise SystemExit(0 if sucesso else 1)
