# Plan B T3 — Smoke Tests Report

- All passed: **True**

```json
{
  "conditions": {
    "S": {
      "returncode": 0,
      "ok": true,
      "seconds": 75.96
    },
    "C1": {
      "returncode": 0,
      "ok": true,
      "seconds": 93.51
    },
    "C2": {
      "returncode": 0,
      "ok": true,
      "seconds": 107.44
    },
    "C3": {
      "returncode": 0,
      "ok": true,
      "seconds": 93.55
    },
    "C4": {
      "returncode": 0,
      "ok": true,
      "seconds": 80.08
    },
    "C5": {
      "returncode": 0,
      "ok": true,
      "seconds": 77.42
    }
  },
  "resume": {
    "ok": true,
    "returncode": 0,
    "ckpt": "/content/planb_drive/smoke_t3/step1_C1/checkpoints/000001"
  },
  "rollout": {
    "ok": true,
    "mesh": "2-bottle3",
    "elapsed_seconds": 4.952,
    "seconds_per_step": 0.2476,
    "rollout": {
      "pose_seed": 99999,
      "material": "glass",
      "condition": "C4",
      "success": false,
      "grasp_attempt": false,
      "time_to_success_steps": null,
      "failure_type": "miss",
      "max_lift_m": 5.662614061090199e-07,
      "steps_executed": 20
    }
  },
  "all_passed": true
}
```
