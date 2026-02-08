# New Repo Launch Checklist

## 1) Initialize and commit

```bash
cd /mnt/c/Users/chenyihao/Documents/GitHub/vessel_seg_clean
git init -b main
git add .
git commit -m "chore: bootstrap clean vessel_seg with CI and perf checks"
```

## 2) Create a new GitHub repository

Create a new empty repo (without README/license), for example:

- `ChenNeuro/vessel_seg_clean`

## 3) Push

```bash
git remote add origin https://github.com/<your-org-or-user>/<new-repo>.git
git push -u origin main
```

## 4) Verify Actions

On GitHub:

1. Open `Actions` tab.
2. Confirm `CI` starts on the first push.
3. Run `Perf Gate` manually via `Run workflow`.

## 5) Optional PR label gate

To trigger perf gate from PR label:

1. Create a PR (feature branch -> `main`).
2. Add label `run-perf-gate`.
3. Confirm `Perf Gate` job runs.

## 6) Suggested branch protection

In `Settings -> Branches -> Add rule` for `main`:

- Require pull request before merging
- Require status checks to pass before merging
  - `Lint + Test + Smoke`
- Require branches to be up to date before merging
