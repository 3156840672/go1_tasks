"""Go2 runner, actor and algorithm configuration for each task family."""

from dataclasses import asdict

from mjlab.rl import RslRlBaseRunnerCfg

from go1_tasks.rl_cfg import (
  AmpPpoAlgorithmCfg,
  CtsPpoAlgorithmCfg,
  HimModelCfg,
  HimPpoAlgorithmCfg,
  PaperAmpModelCfg,
  unitree_go1_ppo_runner_cfg,
)

from .dreamwaq import DreamWaQPpoCfg
from .env_cfgs import GO2_AMP_REFERENCE_PATH, GO2_PAPER_AMP_REFERENCE_PATH


def unitree_go2_ppo_runner_cfg(kind: str) -> RslRlBaseRunnerCfg:
  cfg = unitree_go1_ppo_runner_cfg()
  cfg.experiment_name = f"go2_{kind}"
  if kind in ("rough", "flat"):
    for model in (cfg.actor, cfg.critic):
      model.class_name = "go2_tasks.velocity_model.Go2VelocityModel"
      model.obs_normalization = True
  elif kind == "cts":
    cfg.save_interval = 100
    cfg.actor.class_name = "go1_tasks.cts.CTSActor"
    cfg.algorithm = CtsPpoAlgorithmCfg(**asdict(cfg.algorithm))
    cfg.algorithm.class_name = "go1_tasks.cts.CTSPPO"
  elif kind in ("dreamwaq", "dreamwaq_foot_obs"):
    cfg.obs_groups = {"actor": ("actor",), "critic": ("critic",)}
    cfg.max_iterations = 1000
    cfg.clip_actions = 100.0
    cfg.actor.class_name = "go2_tasks.dreamwaq.DreamWaQActor"
    cfg.algorithm = DreamWaQPpoCfg(**asdict(cfg.algorithm))
    cfg.algorithm.class_name = "go2_tasks.dreamwaq.DreamWaQPPO"
  elif kind == "him":
    # HIMLoco: deployable actor reads only a 6-step proprio history; the
    # estimator is trained inside HIMPPO against the privileged critic obs.
    cfg.actor = HimModelCfg(**asdict(cfg.actor))
    cfg.actor.class_name = "go2_tasks.him.HIMActor"
    cfg.actor.hidden_dims = (512, 256, 128)
    cfg.algorithm = HimPpoAlgorithmCfg(**asdict(cfg.algorithm))
    cfg.algorithm.class_name = "go2_tasks.him.HIMPPO"
    cfg.obs_groups = {"actor": ("actor",), "critic": ("critic",)}
    # HIMLoco clips actions at 100 in the environment; without it a single
    # oversized action is stored in the next observation and feeds back into
    # the history encoder, which is exactly how the first run diverged.
    cfg.clip_actions = 100.0
  elif kind in ("amp", "rough_amp", "paper_amp_teacher"):
    cfg.algorithm = AmpPpoAlgorithmCfg(**asdict(cfg.algorithm))
    cfg.algorithm.reference_path = GO2_AMP_REFERENCE_PATH
    cfg.algorithm.class_name = "go1_tasks.amp.AmpPPO"
    if kind == "paper_amp_teacher":
      cfg.actor = PaperAmpModelCfg(**asdict(cfg.actor))
      cfg.actor.class_name = "go2_tasks.paper_amp.PaperAmpTeacherActor"
      cfg.actor.hidden_dims = (256, 128, 64)
      # Match Table III of Wu et al. for the paper-style teacher.  This task
      # uses 30 seconds of directional Trot plus a short standing reference.
      cfg.algorithm.reference_path = GO2_PAPER_AMP_REFERENCE_PATH
      cfg.algorithm.discriminator_hidden_dims = (1024, 512)
      cfg.algorithm.discriminator_activation = "elu"
      cfg.algorithm.discriminator_state_mode = "paper"
      # Same discriminator regularization split used by the complete AMP
      # reference implementation: light decay on features, strong decay on
      # the scalar classification head. The network dimensions remain exactly
      # those from Table III of the paper.
      cfg.algorithm.amp_reward_weight = 2.0
      cfg.algorithm.discriminator_loss_margin = 0.0
      cfg.algorithm.discriminator_batches_per_iteration = 2
      cfg.algorithm.discriminator_trunk_weight_decay = 1e-3
      cfg.algorithm.discriminator_head_weight_decay = 1e-1
      # Standing references now cover strict zero commands. Include these
      # transitions in style rewards and replay so the discriminator can teach
      # stationary motion instead of merely ignoring in-place stepping.
      cfg.algorithm.zero_command_amp_threshold = 0.0
      cfg.obs_groups = {
        "actor": ("actor", "privileged", "terrain"),
        "critic": ("critic",),
      }
  return cfg


def unitree_go2_paper_amp_runner_cfg() -> RslRlBaseRunnerCfg:
  """Public runner config used by teacher training and student distillation."""
  return unitree_go2_ppo_runner_cfg("paper_amp_teacher")
