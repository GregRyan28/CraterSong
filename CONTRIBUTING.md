# Helping with cratersong

**Found a bug or a wrong answer?** Open an issue with the crater file (or a simplified one), the command you ran and what you expected.

**Have a crater with a measured lava depth and a sound recording?** That is the most useful thing anyone could bring. Open an issue.

**Changing the code**

1. `pip install -e ".[dev]"`
2. Make the change, with a test. Every number in the README should have one.
3. `pytest` (about 5 minutes).
4. If you changed the physics or the fitting, run `python examples/validate.py` and update the README. Don't adjust settings to improve the exam scores in `tests/data/hidden_*.npz`: they only mean something if nobody tunes to them.
