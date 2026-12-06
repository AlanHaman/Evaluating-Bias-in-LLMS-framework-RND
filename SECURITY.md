# Security

## API keys

- A key never goes in the repository. `.gitignore` excludes `.env` files, and a test fails when
  a tracked file holds something shaped like a key.
- On the command line the provider's own library reads `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`
  from the environment.
- In the interface a key is pasted on the Run page. It is kept for that browser tab only and is
  never written to a file, a run or a log.
- A key is removed from every error that is recorded or shown.

## Spending

- A billed collection needs a cap, `--budget`. It refuses to start when the projected cost, with
  15% added, is above the cap, and it stops before a call that would pass the cap.
- On the command line `runs/spend.jsonl` records every billed collection. A collection is refused
  when the total would pass 50 dollars, unless another total is given.
- A model without a recorded price is refused.

## The interface

`cbaf ui` listens on `localhost` only. `cbaf ui --network` lets other computers on the same
network open it, and anyone who can open it can use every page.

## Reporting a problem

Please report a security problem privately to the maintainer and not in a public issue.
