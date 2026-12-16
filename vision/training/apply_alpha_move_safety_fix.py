from pathlib import Path
import ast
import py_compile
import shutil
import time

TARGET = Path(__file__).resolve().parents[1] / 'move_detector.py'
if not TARGET.is_file():
    raise SystemExit('ERROR: run this from ~/Downloads/perception_robot; move_detector.py not found.')

source = TARGET.read_text()
if 'HARD REJECTION: the old implementation only subtracted 0.65' in source:
    raise SystemExit('The move-safety fix is already present. No changes made.')

old = '''                new_p = float(probs[sq, expected_idx])
                # Compare the current frame against the stable pre-move frame.
                # Using probs for both values compared two classes in the SAME
                # post-move frame and discarded the temporal evidence needed
                # to distinguish a real transition from a static misclassification.
                baseline = self.stable_probs if self.stable_probs is not None else probs
                old_p = float(baseline[sq, old_idx])
                class_gain += np.log(new_p + eps) - np.log(old_p + eps)
                if new_p < 0.16:
                    class_ok = False

            # The visual evidence must be concentrated on squares changed by
'''
new = '''                new_p = float(probs[sq, expected_idx])
                # The stable frame must support the OLD piece identity, and
                # the current frame must support the NEW identity. Check both
                # sides of the transition independently on every affected
                # square before scoring the legal move.
                baseline = self.stable_probs if self.stable_probs is not None else probs
                old_p = float(baseline[sq, old_idx])

                # HARD REJECTION: the old implementation only subtracted 0.65
                # when a post-move class probability was below 0.16. That let
                # a visually noisy source square support a wrong legal move
                # (e.g. f1 bishop -> h3) even when the CNN still saw the bishop
                # on f1 or a different piece on h3. Require clear pre-move and
                # post-move class evidence for every affected square.
                if old_p < 0.35 or new_p < 0.35:
                    class_ok = False
                    break

                class_gain += np.log(new_p + eps) - np.log(old_p + eps)

            if not class_ok:
                continue

            # The visual evidence must be concentrated on squares changed by
'''
old2 = '''            if not class_ok:
                score -= 0.65
            scored.append((score, move, after))
'''
new2 = '''            scored.append((score, move, after))
'''

if old not in source:
    raise SystemExit('ERROR: expected move-search code was not found. No changes made; source version may differ.')
if old2 not in source:
    raise SystemExit('ERROR: expected soft-penalty code was not found. No changes made; source version may differ.')

backup = TARGET.with_name(f'move_detector.py.before_move_safety_{time.strftime("%Y%m%d_%H%M%S")}')
shutil.copy2(TARGET, backup)
updated = source.replace(old, new, 1).replace(old2, new2, 1)
TARGET.write_text(updated)

try:
    ast.parse(updated, filename=str(TARGET))
    py_compile.compile(str(TARGET), doraise=True)
except Exception:
    shutil.copy2(backup, TARGET)
    raise

print('SUCCESS: per-square CNN transition hard gate applied.')
print(f'Backup: {backup}')
print('Validation: Python AST parse + py_compile passed.')
print('Checkpoint, metadata, dataset, board_warp.py and robot_hardware.py were not changed.')
