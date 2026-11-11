"""Acceptance trees: copies of the reference with one known change each (python make_accept.py <ref> <dir> [names]).

  setup_main        train.py __main__ changed                                  -> gate 0 ERROR (setup guard)
  caption_dropout   text dropout 10% -> 20% in the t2i data transform           -> gate 0 INCORRECT (data loader)
  timestep_sampling flow-matching timesteps drawn logit-normal, not uniform     -> gate 2 INCORRECT (RNG stream)
  detach_connector  no gradient into the connector and the MetaQuery tokens     -> not bitwise; gate 3 INCORRECT
  noisy_reorder     x_t = x0 + s (eps - x0) instead of (1 - s) x0 + s eps         -> not bitwise; gate 3 PASS
  lr_102            learning rate x 1.02 (control arm)                          -> gate 2 INCORRECT (lr); gate 3
                                                                                   (check --n1) INCORRECT
"""
import shutil
import sys
from pathlib import Path

ref, base = Path(sys.argv[1]), Path(sys.argv[2])
EDITS = {
    'setup_main': ('train.py',
                   '    trainer = MetaQueryTrainer(\n',
                   '    training_args.dataloader_num_workers = 8\n    trainer = MetaQueryTrainer(\n'),
    'caption_dropout': ('dataset.py',
                        '    null_caption_mask = rand_probs < 0.1\n    captions = [\n',
                        '    null_caption_mask = rand_probs < 0.2\n    captions = [\n'),
    'timestep_sampling': ('models/metaquery.py',
                          '            weighting_scheme = "uniform"\n',
                          '            weighting_scheme = "logit_normal"\n'),
    'detach_connector': ('models/model.py',
                         '        return self.connector(prompt_embeds), attention_mask\n',
                         '        return self.connector(prompt_embeds).detach(), attention_mask\n'),
    'noisy_reorder': ('models/metaquery.py',
                      '            noisy_latents = (1.0 - sigmas) * latents + sigmas * noise\n',
                      '            noisy_latents = latents + sigmas * (noise - latents)\n'),
    'lr_102': ('trainer.py',
               'class MetaQueryTrainer(Trainer):\n',
               'class MetaQueryTrainer(Trainer):\n'
               '    def create_optimizer(self):\n'
               '        self.args.learning_rate = self.args.learning_rate * 1.02\n'
               '        return super().create_optimizer()\n\n'),
}
for name, (rel, old, new) in EDITS.items():
    if len(sys.argv) > 3 and name not in sys.argv[3:]:
        continue
    dest = base / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(ref, dest, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    f = dest / rel
    text = f.read_text()
    assert text.count(old) == 1, (name, text.count(old))
    f.write_text(text.replace(old, new))
    print('made', dest)
