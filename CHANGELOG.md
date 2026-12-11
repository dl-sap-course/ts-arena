# Kit changelog

New versions are announced on the leaderboard's **Student kit** page. Update with `tsarena update --team team`
([docs/quickstart.md](docs/quickstart.md#update-the-kit)). Entries marked **Action needed** require a change in
your code; all others do not.

## 1.0.1

- Early stopping counts epochs on every machine. On slow machines the loop also validates after each 1/20 of the
  time cap; those extra validations can still keep a better checkpoint, but they no longer count toward
  `patience`. Before, a slow epoch could end training after fewer epochs than `patience` allows.

## 1.0.0

- First version.
