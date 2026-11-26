# Contributing

Thanks for helping improve Reality GPT Lab. Contributions should keep the project easy to run, inspect, and learn from.

## Before opening a pull request

1. Open an issue first for large changes so the scope can be discussed.
2. Keep changes focused and explain user-visible behavior in the pull-request description.
3. Add or update tests when changing behavior.
4. Run the tests from the repository root:

   ```console
   python -m unittest discover -s tests -v
   ```

5. Update the README or relevant documentation when commands, limitations, or public behavior change.

## Pull requests

Include a concise summary, the reason for the change, and the validation you ran. Call out any changes to model behavior, saved checkpoints, or compatibility. Do not include private datasets, credentials, or model weights unless you have the right to redistribute them and the change has been discussed.

By submitting a contribution, you agree that it may be distributed under this repository's MIT License.
