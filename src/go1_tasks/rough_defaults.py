"""Shared Rough training defaults for Go1, Go2 and As2-W."""

from dataclasses import replace

COMMAND_RESAMPLING_S = (6.0, 10.0)
MAX_INITIAL_LEVEL = 1


def configure_rough_terrain(terrain, *, play: bool) -> None:
  """Use the same slopes and closed stairs without mutating mjlab's preset."""
  generator = terrain.terrain_generator
  assert generator is not None
  subs = dict(generator.sub_terrains)
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    subs[name] = replace(subs[name], step_height_range=(0.0, 0.18))
  for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
    subs[name] = replace(subs[name], slope_range=(0.0, 0.5))
  terrain.terrain_generator = replace(generator, sub_terrains=subs)
  if not play:
    terrain.max_init_terrain_level = MAX_INITIAL_LEVEL
