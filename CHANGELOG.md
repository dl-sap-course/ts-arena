# Kit changelog

New versions are announced on the leaderboard's **Student kit** page. Update with `tsarena update --team team`
([docs/quickstart.md](docs/quickstart.md#update-the-kit)). Entries marked **Action needed** require a change in
your code; all others do not.

## 1.0.6

- The leaderboard shows each team's counted submission with the best public score, not the latest. Your My
  team page lists all your submissions, marks the one on the leaderboard and charts your progress. The upload
  steps in the quickstart match the current Submit tab (no label to choose).

## 1.0.5

- `tsarena --version` prints the installed kit version. The update section of the quickstart also shows how
  to update by hand (git or zip).

## 1.0.4

- No more nomination. Your counted submission with the best weekly score (public and hidden combined) is your
  final candidate; it is re-run with 3 seeds for the final ranking. The team page marks it. The `nominate`
  label is gone.

## 1.0.3

- Submissions are open now. Upload with the single label `submit`; the receipt time sets the week (Monday to
  Sunday, Europe/Rome). One counted submission per week, as before. Uploads labelled `submit-wNN` still work.
- New uploads start within minutes, first come first served: smoke tests, then the public tasks of every
  counted submission, then their hidden tasks.
- Every counted submission also runs the hidden tasks once. The feedback shows how many hidden runs ran or
  failed and one coarse score per regime (RULES § 11); nothing else about the hidden tasks is released.

## 1.0.2

- The statelessness check re-predicts each checked window inside its original batch (after one warm-up call)
  instead of alone. GPUs round slightly differently for a single window than for a full batch, which made
  some honest models fail. State kept across calls is still caught.
- RULES § 7 states that a window's prediction may depend only on that window, never on the other windows in
  its batch.

## 1.0.1

- Early stopping counts epochs on every machine. On slow machines the loop also validates after each 1/20 of the
  time cap; those extra validations can still keep a better checkpoint, but they no longer count toward
  `patience`. Before, a slow epoch could end training after fewer epochs than `patience` allows.

## 1.0.0

- First version.
