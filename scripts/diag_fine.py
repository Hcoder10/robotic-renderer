from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import cv2
import torch

from g1_draw.corpus import build_fine_arrows_and_text_task, build_openui_card_task, build_openui_flowchart_task
from g1_draw.rl.drawing_env import G1PrecisionDrawEnv, RLConfig
from g1_draw.rl.ppo_trainer import load_checkpoint
from g1_draw.sim.configs import TOOLS, make_surface_preset


def eval_and_save(name: str, surf, tool, task, policy, obs_rms, out_dir: Path, coff=(0.0, 0.0, 0.0015)) -> None:
    cfg = RLConfig(domain_randomize=False, canvas_res=(640, 480))
    env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=surf, fixed_tool=tool, fixed_task=task, seed=7)
    obs, _ = env.reset(surface=surf, tool=tool, task=task, full_task=True)
    assert env.sim is not None
    env.sim.calib_offset_m = np.asarray(coff, dtype=np.float64)
    env.sim.sway_amp_m = 0.002

    errs, fk_errs, flex_errs, corner_errs = [], [], [], []
    max_slip = 0.0
    dropped = False
    for _ in range(9500):
        if policy is None:
            act = np.zeros(env.act_dim, dtype=np.float32)
        else:
            n_obs = obs_rms.normalize(obs)
            act = policy.act_deterministic(torch.as_tensor(n_obs).unsqueeze(0)).squeeze(0).numpy()
        wp = env._cur_wp(0)
        obs, _, term, trunc, info = env.step(act)
        max_slip = max(max_slip, float(info.get("slip_mm", 0.0)))
        dropped = dropped or bool(info.get("dropped", False))
        if info["pen_down"]:
            errs.append(info["dist_uv_mm"])
            c_t = np.asarray(env.sim.surface.center)
            u_t, v_t, _ = env.sim.surface.frame_axes()
            tip_fk, _ = env.sim.get_fk_pen_tip_world()
            tip_real, _ = env.sim.get_pen_tip_world()
            dfk = tip_fk - c_t
            fk_errs.append(float(np.hypot(np.dot(dfk, u_t) - wp.u_m, np.dot(dfk, v_t) - wp.v_m) * 1000.0))
            flex_errs.append(float(np.hypot(np.dot(tip_real - tip_fk, u_t), np.dot(tip_real - tip_fk, v_t)) * 1000.0))
            if wp.curvature > 18.0:
                corner_errs.append(info["dist_uv_mm"])
        if term or trunc:
            break

    m = env.sim.canvas.compute_metrics()
    comp = env.sim.canvas.make_comparison_image()
    cv2.imwrite(str(out_dir / f"{name}.png"), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
    env.close()
    print(
        f"[{name:20s}] Chamfer={m.chamfer_mm:.2f}mm | Rec@1.5mm={m.target_recall_1_5mm*100:.1f}% | "
        f"Rec@3mm={m.target_recall_3mm*100:.1f}% | IoU={m.iou:.2f} | Smudge={m.smudge_ratio*100:.2f}% | "
        f"Slip={max_slip:.1f}mm {'DROP' if dropped else 'HELD'} | "
        f"medErr={np.median(errs):.2f}mm medFlex={np.median(flex_errs):.2f}mm "
        f"cornerP90={np.percentile(corner_errs,90) if corner_errs else 0:.2f}mm",
        flush=True,
    )


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/diag_v2_base")
    out_dir.mkdir(parents=True, exist_ok=True)
    if ckpt is not None and ckpt.exists():
        policy, obs_rms, _ = load_checkpoint(ckpt, device="cpu")
    else:
        policy, obs_rms = None, None

    fwb = make_surface_preset("flat_whiteboard", width=0.34, height=0.22)
    eval_and_save("flat_wb_fine", fwb, TOOLS["dry_erase"], build_fine_arrows_and_text_task(fwb.width, fwb.height), policy, obs_rms, out_dir, coff=(0.0, 0.0, 0.0015))

    pd = make_surface_preset("paper_desk", width=0.28, height=0.216)
    eval_and_save("paper_flowchart", pd, TOOLS["pen"], build_openui_flowchart_task(pd.width, pd.height, ("ASK", "UI", "G1")), policy, obs_rms, out_dir, coff=(0.0, 0.0, 0.002))

    wb = make_surface_preset("whiteboard", width=0.38, height=0.28)
    eval_and_save("wb_card", wb, TOOLS["dry_erase"], build_openui_card_task(wb.width, wb.height, "OPENUI", "RUN:", [("GO", "Run")], sketch_name="robot"), policy, obs_rms, out_dir, coff=(-0.002, 0.0, 0.001))


if __name__ == "__main__":
    main()
