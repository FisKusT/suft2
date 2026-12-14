"""Max reward normalization for the Atari 100K games.

Instead of clipping every reward to [-1, 1], each positive reward is divided by
the game's largest positive reward and each negative reward by the absolute
value of the game's most negative reward, so the relative values of the game's
events are kept while the rewards stay in [-1, 1].

The Atari 100K games are filled in from their AtariAge manuals (the links on
each game's ALE docs page) and the signs from the ALE game source, except
Assault, which has no point values in either. A game whose entry is (0, 0) is
not configured, and running it with the hardcoded max values raises an error.

Two ways to apply it (DataEfficientAtariRunner.reward_normalization):
  'max': normalize_rewards() with the hardcoded values, before the rewards are
    stored in the replay buffer.
  'max_at_sampling': the buffer stores the raw rewards and a RewardNormalizer
    normalizes them when a batch is sampled, with either the hardcoded values
    or the max values learned from the rewards seen so far in training
    (DataEfficientAtariRunner.reward_max_source).
"""

from absl import logging
import numpy as np


# game: (largest positive reward, absolute value of the most negative reward)
# A value of 0 means the game has no rewards of that sign. With 'max', a reward
# of that sign then raises an error; with 'max_at_sampling' it is not divided.
MAX_REWARDS = {
    # 3rd Surprise prize 5,000 (eggs 10, pulsar 100, aliens 500-2,000).
    'Alien': (5000, 0),
    # Catching a chicken 100 (line 1-6, box 50).
    'Amidar': (100, 0),
    # Neither the manual nor the ALE docs give point values: not set.
    'Assault': (0, 0),
    # Obelix objects and Surprise Object 500 (Asterix objects 50-300).
    'Asterix': (500, 0),
    # Heistown leave-town bonus $372 + $372 x 7 levels (derived from the
    # manual's rule). Banks $10-$90, cop cars $10-$50.
    'BankHeist': (2976, 0),
    # Saucer 5,000 (tank 1,000, fighter 2,000, supertank 3,000).
    'BattleZone': (5000, 0),
    # Long jab 1, close power punch 2, K.O. at 100. ALE's reward is the change in
    # (your score - opponent's score), so an opponent's power punch gives -2.
    'Boxing': (2, 2),
    # Red/orange bricks 7 (yellow/green 4, aqua/blue 1).
    'Breakout': (7, 0),
    # Wave bonus 12 trucks x wave 10 x 100 (derived). Helicopter 100,
    # jet 200.
    'ChopperCommand': (12000, 0),
    # Building 4 top bonus 400,000 (rows 100-400). The manual's -100
    # deductions are not rewards: ALE clamps CrazyClimber's reward to >= 0.
    'CrazyClimber': (400000, 0),
    # Diving demon in waves 11-12: 140 (demons 10-35, split 40-70).
    'DemonAttack': (140, 0),
    # One point per crossing. ALE clamps each frame's reward to [0, 1].
    'Freeway': (1, 0),
    # Entering the igloo from level 9 on: 1,440 (iceblock 10-90, fish 200).
    # The degree bonus (10 x degree x level) has no max in the manual.
    'Frostbite': (1440, 0),
    # Gopher bonked 100 (tunnel section filled 20).
    'Gopher': (100, 0),
    # Rescue miner 1,000 (critter 50, dynamite left 50, wall 75). The power
    # bonus per unit has no value in the manual.
    'Hero': (1000, 0),
    # Mission accomplished 5,000 (targets 50-500).
    'Jamesbond': (5000, 0),
    # Bonus timer, starts at 2,000 (monkey/apple 100-200, fruit 100-800).
    'Kangaroo': (2000, 0),
    # Destroying the Beast 3,000 (slayers 10-90, web 40-60, cocoon 500,
    # prison chunk 70).
    'Krull': (3000, 0),
    # Gang Master 10,000 (henchmen 100 up to Lightning Magician 5,000). The
    # end-of-level time (x10) and energy (x100) bonuses have no max in the manual.
    'KungFuMaster': (10000, 0),
    # Banana 5,000 (dot 10, pill 50, fruit 100-2,000, ghosts 200-1,600).
    'MsPacman': (5000, 0),
    # +1 per point won, -1 per point the CPU wins (ALE: change in player - CPU).
    'Pong': (1, 1),
    # Nabbing or booking Le Fiend 25,000. Demerits -1 to -1,000
    # (dagger -1,000).
    'PrivateEye': (25000, 1000),
    # Cube 25, green ball 100, Sam 300, Coily off the pyramid 500,
    # round bonus 3100. The score never goes down.
    'Qbert': (3100, 0),
    # Birdseed pile up to 1,000 and truck hitting Wile E. 1,000
    # (steel shot 100, mine 200).
    'RoadRunner': (1000, 0),
    # Rescued diver up to 1,000 (sharks/subs 20-90). Gold ingots and the
    # oxygen bonus have no value in the manual.
    'Seaquest': (1000, 0),
    # Jump on truck 175 (items 50-75, other cars 100-150).
    'UpNDown': (175, 0),
}
# Same key format as DataEfficientAtariRunner.game_name.
MAX_REWARDS = {k.lower(): v for k, v in MAX_REWARDS.items()}


def check_game(game):
  """Raises a ValueError if the game has no max rewards configured."""
  if game not in MAX_REWARDS:
    raise ValueError(f'Max reward normalization: unknown game {game!r}.')
  if MAX_REWARDS[game] == (0, 0):
    raise ValueError(
        f'Max reward normalization: no max rewards set for {game!r}. Fill in '
        'its entry in bbf/reward_normalization.py, or use '
        "DataEfficientAtariRunner.reward_max_source = 'learned' or "
        "DataEfficientAtariRunner.reward_normalization = 'clip'.")


def normalize_rewards(rewards, game):
  """Divides positive rewards by the positive max and negative by the negative.

  Args:
    rewards: np.ndarray of raw rewards, one per environment.
    game: str, the game name in DataEfficientAtariRunner.game_name format.

  Returns:
    np.ndarray of the normalized rewards, clipped to [-1, 1] in case several
    events in one agent step add up to more than the max.
  """
  pos_max, neg_max = MAX_REWARDS[game]
  rewards = np.asarray(rewards, dtype=np.float64)
  positive = rewards > 0
  negative = rewards < 0
  if pos_max == 0 and positive.any():
    raise ValueError(
        f'Max reward normalization: {game!r} gave the positive reward '
        f'{rewards[positive].max()} but its positive max is 0.')
  if neg_max == 0 and negative.any():
    raise ValueError(
        f'Max reward normalization: {game!r} gave the negative reward '
        f'{rewards[negative].min()} but its negative max is 0.')
  normalized = np.zeros_like(rewards)
  if pos_max:
    normalized[positive] = rewards[positive] / pos_max
  if neg_max:
    normalized[negative] = rewards[negative] / neg_max
  return np.clip(normalized, -1, 1)


class RewardNormalizer:
  """Normalizes raw rewards when the replay buffer samples them.

  Positive rewards are divided by pos_max and negative rewards by neg_max (the
  absolute value of the most negative reward). A max of 0 means no division
  for that sign. The result is clipped to [-1, 1].

  source 'hardcoded' takes the max values from MAX_REWARDS. source 'learned'
  starts both at 0 and raises them in update() whenever a training reward
  exceeds them, so every stored reward is divided by a max at least as large
  as itself.
  """

  def __init__(self, game, source):
    if source not in ('hardcoded', 'learned'):
      raise ValueError(
          f"Unknown reward_max_source {source!r}, expected 'hardcoded' or "
          "'learned'.")
    self.game = game
    self.source = source
    if source == 'hardcoded':
      check_game(game)
      self.pos_max, self.neg_max = (float(v) for v in MAX_REWARDS[game])
    else:
      self.pos_max, self.neg_max = 0.0, 0.0
    logging.info('Reward normalization at sampling (%s max values) for %s: '
                 'positive max %g, negative max %g', source, game,
                 self.pos_max, self.neg_max)

  def update(self, rewards, step):
    """Raises the learned max values to cover `rewards` (raw, training only).

    Args:
      rewards: np.ndarray of raw rewards from one agent step.
      step: int, the training step, for the log line.
    """
    if self.source != 'learned':
      return
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.size == 0:
      return
    top, bottom = float(rewards.max()), float(-rewards.min())
    if top > self.pos_max:
      logging.info('New learned positive reward max for %s at step %d: '
                   '%g (was %g)', self.game, step, top, self.pos_max)
      self.pos_max = top
    if bottom > self.neg_max:
      logging.info('New learned negative reward max (abs) for %s at step %d: '
                   '%g (was %g)', self.game, step, bottom, self.neg_max)
      self.neg_max = bottom

  def __call__(self, rewards):
    """Returns the normalized rewards, same shape as `rewards`."""
    # Read once: the replay sampler calls this from the prefetch thread.
    pos_max, neg_max = self.pos_max, self.neg_max
    rewards = np.asarray(rewards, dtype=np.float32)
    normalized = rewards.copy()
    if pos_max > 0:
      normalized = np.where(rewards > 0, rewards / pos_max, normalized)
    if neg_max > 0:
      normalized = np.where(rewards < 0, rewards / neg_max, normalized)
    return np.clip(normalized, -1, 1)
