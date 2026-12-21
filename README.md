# Robotic Renderer

Imagine if a robot could render text and UI on a real whiteboard instead of a screen. **Robotic Renderer** turns a Unitree G1 humanoid into a physical OpenUI renderer that draws interactive interfaces onto whiteboards and paper, reads back what you check off, and responds in the real world.

Built for the **OpenUI "Burn The Chat" Buildathon**.

## What it does

- **Draws on real surfaces, without being bolted down:** Trained a G1 humanoid policy to write across different heights, tilts, vertical whiteboards, flat tables, and loose paper on a desk, running on top of a full-body balancing controller so the robot stays planted on its own two feet while writing, erasing, or pinning paper with its other hand.
- **Speaks OpenUI (`openui-lang`):** Parses `openui-lang` component trees (`Card`, `Header`, `Row`, `Checkbox`, `@ToAssistant(...)`) and compiles them into clean physical marker strokes and interactive camera hitboxes on the board.
- **Two-way physical interaction:** After drawing checkboxes, the G1 steps back and watches the whiteboard through its head camera. Check a box with a real dry-erase marker and it detects your choice and renders the next screen right back.
- **Real-world contact & tactile adaptation:** Before writing on hardware, the G1 gently probes the whiteboard to map the exact surface depth in front of it, then uses joint torque estimation plus BrainCo Revo 2 dexterous hand tactile sensing to adjust writing pressure and regrip on the fly if the marker slips.

## Example OpenUI Program

```openui
root = Card([header, choices])
header = Header("GO?")
choices = Row([opt_yes, opt_no])
opt_yes = Checkbox("Y", @ToAssistant("ROBOTIC RENDERER"))
opt_no = Checkbox("N", @ToAssistant("HI G1"))
```

The G1 compiles this directly into physical whiteboard strokes (`GO?` and `[ ] Y   [ ] N`), monitors both checkbox hitboxes with its head camera, and automatically renders the next `openui-lang` view when you mark your choice.

## Repo Layout

```text
src/g1_draw/
  llm/
    openui_lang.py           # OpenUI Lang parser & physical whiteboard stroke/hitbox compiler
    whiteboard_agent.py      # Prompt -> OpenUI Lang / stroke planner
  control/
    wbc_balance.py           # Full-body standing balance controller (29-DOF G1)
    tactile_admittance.py    # Surface touch-off calibration & compliant stroke tracking
    surface_actions.py       # Bimanual erasing & paper sheet pinning/swapping
  rl/
    drawing_env_v4.py        # Free-base MuJoCo precision drawing environment
  deploy/
    g1_burn_the_chat_deploy.py  # Real Unitree G1 + Revo 2 hardware deployment stack
    vision_full_loop.py      # Head D435i board detection & human checkmark readback
scripts/
  g1_remote_hub.py           # Zero-power handheld remote standby launcher for G1 PC2
  eval_generalization.py     # Multi-surface & unseen generalization benchmark
  run_continuous_closed_loop.py  # End-to-end MuJoCo closed-loop draw -> check -> erase -> draw
```

## Quick Start

### Simulation (MuJoCo)
```bash
PYTHONPATH=.:src python scripts/eval_generalization.py
```

### Real Unitree G1 Hardware (PC2)
```bash
PYTHONPATH=.:src python scripts/g1_remote_hub.py --marker-mode fingertips --duration-s 380
```
Handheld remote controls: `L1` open hand, `R1` two-stage marker grasp, `Y` cycle OpenUI prompt, `START` enter standing hold, `A` probe & render, `X` confirm selection / rerun, `B` instant passive-damping E-stop.
