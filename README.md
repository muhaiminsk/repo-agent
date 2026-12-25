# repo-agent

An agent that investigates a code repository on its own. It maps the code, finds bugs, writes and runs
tests, proposes fixes, and drafts a pull request. Every fix it proposes has been applied to a scratch copy
of the repository and kept only because the tests passed with it.

**At a glance**

- Runs with no model at all (static analysis, generated tests, rule-based fixes), and adds model steps
  through any OpenAI-compatible endpoint, including a free local Ollama server.
- On the bundled demo package it finds all 5 static bugs, finds 2 crashing functions, and proposes
  5 fixes that the tests accept.
- On a real library (humanize 4.17.0) its generated tests cover 5 of 36 functions and catch 26.4% of
  planted bugs in those functions. That number is low, and the Limits section says why.
- Repository content is treated as untrusted data. Text that reads like instructions to an AI agent
  is flagged, and can be withheld from the model.

## What it does

| Step | How | Needs a model |
| --- | --- | --- |
| Map the code | Python `ast`; Java via `javalang` (classes, methods, dependencies) | No |
| Find bugs | 10 AST rules, plus calls that crash on simple inputs | No |
| Generate tests | Calls typed, side-effect-free functions with boundary inputs and pins the results | No |
| Run tests | Child process with a stripped environment, CPU, memory and time limits | No |
| Analyze failures | Maps a failing test to the function it exercises | No |
| Propose fixes | Rule-based rewrites; model rewrite of the function a failing test points to | Optional |
| Verify fixes | Scratch copy plus full test run; a fix that adds a failing test is dropped | No |
| Pull request | Report, patch files and PR text by default; branch, push and PR are opt-in | No |

## Results

All numbers below were produced by the commands shown, on the code in this repository.

### Demo package (`examples/shopcart`, bugs planted on purpose)

`python -m repo_agent investigate examples/shopcart --out out/demo`

| Measure | Value |
| --- | --- |
| Static findings | 5 (mutable default, `== None`, index overrun, bare except, `is` with a literal) |
| Crashing calls found | 5 calls across 2 functions |
| Fixes proposed and verified | 5 |
| Crashing calls resolved by those fixes | 4 of 5 (the fifth needs a design decision and is reported as open) |
| Tests in the verification run | 115 (3 human-written, 112 generated) |
| Human-written failing test | 1, left failing without a model; fixed in the test suite with a scripted model |

The demo is a sanity check, not evidence: the same person wrote the bugs and the detectors.

### Mutation score of the generated tests

Each mutant is the original code with one small bug planted (flipped comparison, wrong operator,
off-by-one constant, `and` for `or`, dropped return value). A mutant is caught when a generated test fails.

| Target | Functions with tests | Tests | Mutants | Caught in tested functions | Caught overall |
| --- | --- | --- | --- | --- | --- |
| `examples/shopcart` | 11 of 11 | 117 | 47 | 85.1% | 85.1% |
| humanize 4.17.0 | 5 of 36 | 60 | 199 | 26.4% (of 121) | 19.1% |

Reproduce:

```bash
python -m repo_agent eval examples/shopcart --out out/eval
pip install humanize==4.17.0
python scripts/eval_on_package.py humanize --out out/humanize
```

On humanize the tool reported no static findings and no crashing calls, which is the right answer for
a mature library.

## Run it

```bash
git clone https://github.com/muhaiminsk/repo-agent.git
cd repo-agent
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest -q                                     # 42 tests

repo-agent map examples/java-sample           # structure map of a Java project
repo-agent investigate examples/shopcart --out out/demo
cat out/demo/report.md
```

With a local model (free, through [Ollama](https://ollama.com)):

```bash
ollama pull qwen2.5-coder:7b
repo-agent investigate path/to/repo --out out/run --model qwen2.5-coder:7b --review --llm-tests 5
```

To turn verified fixes into a branch and a pull request, after reading `out/run/patches/`:

```bash
repo-agent pr path/to/repo --out out/run --branch repo-agent/fixes            # local commit only
GITHUB_TOKEN=... repo-agent pr path/to/repo --out out/run --push --open-pr --yes
```

Nothing is pushed without `--yes`.

## How the pieces work

- **Generated tests** (`testgen.py`). For each public top-level function with typed parameters and no
  visible side effects, required parameters take every combination of a few boundary values while
  optional parameters keep their declared defaults; then each optional parameter is varied alone.
  Calls run three times in different orders, and a result is pinned only if it is identical every
  time, which filters out functions with hidden state.
- **Crash findings.** A call that raises a programming-error exception (`IndexError`,
  `ZeroDivisionError`, `TypeError` and similar) while every optional parameter is at its default is
  reported as a likely bug. A bad value for an optional parameter failing validation is not.
- **Fix verification** (`fixer.py`). The set of failing tests is recorded before any change. A
  candidate fix is accepted only if it adds no failing test and nothing times out. A model reply must
  contain exactly the one function it was asked to rewrite; anything else is rejected.
- **Untrusted content** (`llm.py`). Source code sent to a model is wrapped in markers and labeled as
  data. Lines that read like instructions to an AI agent are listed in the report, and `--strict`
  withholds those files from the model.
- **Sandbox** (`sandbox.py`). Target code runs in a child process with no inherited environment
  variables, so tokens and proxies in your shell are not visible to it.

## Limits

- **Coverage of real code is low.** Test generation only handles functions whose parameters are
  simple typed values. On humanize that is 5 of 36 functions: 16 are private, 9 take types the sampler
  does not know, 4 take no parameters, 2 take more than four. Methods and classes are not covered.
- **Generated tests pin behaviour, including wrong behaviour.** They are regression tests. They can
  not tell a correct result from an incorrect one that is stable.
- **Java support is the structure map only.** No Java tests are generated or run.
- **The model steps have not been evaluated with a real model in this repository.** They are covered
  by tests that use a scripted model, which checks the control flow and the safety checks, not model
  quality.
- **The sandbox is not a security boundary.** It limits time, CPU and memory and hides the
  environment, but it does not isolate the network or the filesystem. Run the agent inside a
  container or VM for a repository you do not trust.
- **Opening a pull request through the GitHub API is tested against a mock**, not against GitHub.
  Committing and pushing a branch are tested against a local remote.

## Layout

```
repo_agent/
  mapper.py     code map for Python and Java
  findings.py   static bug rules
  testgen.py    generated tests and crash findings
  sandbox.py    isolated test runs
  fixer.py      rule-based and model fixes, with verification
  mutate.py     mutation operators
  evaluate.py   mutation-score evaluation
  llm.py        model client and untrusted-content guard
  pr.py         branch, push and pull request
  agent.py      orchestrator and command line
examples/       demo Python package and a small Java project
tests/          42 tests
```

## License

MIT
