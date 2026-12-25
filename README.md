# Smart Review Scheduler (spaced-repetition-scheduler)

English | [中文](README.zh-CN.md)

You forget problems you have already solved. With only 45 minutes today, which ones should you review first?

This tool estimates, for each problem, how likely you are to still remember it, then picks the ones most worth reviewing within the time you have. The longer you use it, the better it knows how fast you forget.

- It never runs over time: it counts the minutes each problem takes, instead of "10 problems a day".
- You can set an interview date. The closer it gets, the more the plan favours what you will remember on that day.
- All data stays in one file on your own computer.

![What to review today](docs/images/today.png)

*Today's plan: the chosen problems on the left and the forgetting curve on the right. The interface is in Chinese.*

## Results

**With the same review time, after 180 days students remember 81.2% of problems on average. With fixed intervals (days 3, 7, 16, 35 and 90) it is 78.3%.** That is 2.9 percentage points more (95% range 2.6 to 3.3), and 86% of the 300 students did better.

Put another way: fixed intervals need 18% more time to catch up with my method (compared with 81.0% without personalisation).

![Each method compared with fixed intervals](docs/images/methods.png)

*Percentage points remembered above fixed intervals on day 180, with 95% ranges. From the top: true parameters known (upper limit), my method with personalisation, my method, SM-2, "most nearly forgotten first", Leitner boxes. Chart labels are in Chinese.*

| Method | Average remembered on day 180 | Compared with fixed intervals |
|---|---|---|
| Fixed intervals | 78.3% | |
| Leitner boxes (the interval doubles each time) | 77.9% | −0.4 |
| SM-2 (the older Anki) | 78.4% | +0.1 |
| A memory model, but "most nearly forgotten first" | 78.1% | −0.1 |
| **My method: memory model + knapsack planning** | **81.0%** | **+2.7** |
| **My method + personalisation** | **81.2%** | **+2.9** |
| Upper limit: told each student's true parameters | 81.9% | +3.6 |

The most important finding: **having a memory model but scheduling "most nearly forgotten first" did not help at all.** The question is not "is it about to be forgotten?" but "how much more will I remember later if I review it now?".

My method does two things that "most nearly forgotten first" does not: it counts the gain and it counts the time. Keeping only one at a time shows where the improvement comes from (200 simulated students, a different group from the one above):

| | Compared with fixed intervals | 95% range |
|---|---|---|
| Most nearly forgotten first (neither) | −0.3 | −1.0 to +0.4 |
| Time only | +1.2 | +0.7 to +1.8 |
| Gain only | +2.1 | +1.8 to +2.5 |
| Both, greedy: highest gain per minute first | +2.4 | +2.1 to +2.8 |
| Both, knapsack (my method) | +2.7 | +2.3 to +3.0 |

Most of the improvement comes from counting the gain. Knapsack is only slightly better than greedy, but it is guaranteed to be optimal and it is not slow (about 5 ms for 1,000 problems).

### The students are simulated, and this matters

There is no public record of people reviewing coding problems, so the students are simulated:

- Each student's 21 memory parameters come from a real Anki user. These users were not used in training.
- Every method gets the same problems, the same time and the same luck, and cannot see the true parameters.
- In the simulation, real memory follows the same formula. Real people are not this obedient, so the real improvement will be smaller than 2.9.

I also checked the memory model on 12,580 reviews made by one real user over half a year (first 70% for training, last 30% for testing; lower is better):

| Reviews used | Default parameters | Own records only | Own records + prior |
|---|---|---|---|
| 100 | 0.428 | 0.506 | 0.427 |
| 400 | 0.428 | 1.936 | 0.432 |
| 8,806 | 0.428 | 0.425 | 0.426 |

For this person the default parameters are already very accurate, and personalisation is only slightly better. What the prior does: when there are few records, it stops the model from learning absurd parameters.

## How to use

You need Python 3.12 or 3.13.

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m srs demo                     # build a demo database
python -m srs web                      # open http://127.0.0.1:8001
```

The web page and command line messages are in Chinese.

With your own problems:

```bash
python -m srs --db my.db import problems.csv       # columns: name, difficulty, minutes, topic, url
python -m srs --db my.db new                       # problems you have not done yet
python -m srs --db my.db done 1 3 --took 18        # problem 1, rating 3 (got it), took 18 minutes
python -m srs --db my.db today --minutes 45 --exam 2027-03-01
python -m srs --db my.db learn                     # learn your own parameters once you have 50 records
```

Ratings: 1 forgot, 2 hard, 3 got it, 4 easy. Chinese column names also work in the CSV.

## How it works

```mermaid
flowchart LR
  A[(Review records<br>date, problem, rating)] --> B[Memory model FSRS-6<br>stability and difficulty of each problem]
  P[8,000 real users<br>spread of parameters] --> C[Personalisation<br>prior + own records]
  A --> C --> B
  B --> D[Gain of each problem<br>how much more you remember 15 days after reviewing]
  T[Minutes available today] --> E[Knapsack algorithm]
  D --> E --> F[Today's plan]
  F --> A
```

| Problem | Approach | Why |
|---|---|---|
| Do you still remember it after t days? | The FSRS-6 formula (used by Anki now), implemented myself | Forgetting is fast at first and slower later, so a power function is closer to real people than an exponential. Compared with the official package over 2,400 steps: the numbers are the same |
| Everyone forgets at a different speed | Empirical Bayes: first look at how parameters are spread across 8,000 real users, then adjust with your own records | There are 21 parameters and only a few dozen records at the start, so training directly would learn chance patterns |
| Which one to review first | Gain = chance of remembering after a review − chance without it, averaging the "forgot" and "remembered" cases by their probability | A nearly forgotten problem is not always worth it; what counts is what the time buys |
| How to stay within the time | 0/1 knapsack with dynamic programming | It gives the true optimum, not "close enough". Compared with brute force 300 times: always the same |
| What if the parameters change? | Store only review records; recompute stability and difficulty each time | Old and new parameters are never mixed |

![The more records, the better the estimate](docs/images/personal.png)

*How far the estimated memory is from the true memory, in percentage points (lower is better). Orange: your own records only. Blue: your own records plus patterns from 8,000 real users. Dashed: default parameters for everyone.*

## Limitations

- As said above, the students are simulated, so the real improvement will be smaller.
- The parameters come from people learning words and flashcards, not solving coding problems. With more practice, your own records slowly correct this.
- It plans only today, not the next few days. If you know you will have no time tomorrow, it will not give you more today.
- Each problem is treated on its own. In reality, solving one binary search problem also helps you remember the others.
- I first meant to train on Duolingo's public data, then dropped it: there, 92.1% of answers within 5 minutes are correct and still 86.7% after 120 days or more. The difference is too small to resemble coding problems. The check is in `benchmarks/duolingo_check.py`.

## Run the tests yourself

```bash
pip install -r requirements-dev.txt
python -m pytest                              # 44 tests
python scripts/get_data.py                    # download public data, about 24 MB
python benchmarks/memory_benchmark.py         # about 6 minutes; rebuilds srs/prior.json
python benchmarks/schedule_benchmark.py       # about 14 minutes (2 CPUs)
python benchmarks/ablation.py                 # about 1 minute
python benchmarks/duolingo_check.py
python scripts/make_figures.py
```

## Files

```
srs/
  memory.py         memory model: the forgetting curve and how a review changes it
  personal.py       personalisation: prior + own records
  prior.json        mean and covariance of 8,000 real users' parameters (no personal records)
  scheduler.py      gain and knapsack
  simulate.py       simulated students, comparison of 7 methods
  store.py          SQLite
  web.py            web page
benchmarks/         tests
results/            results
```

## Credits

- The idea comes from [viviannnl/leetcode-coach](https://github.com/viviannnl/leetcode-coach) (reminders to review coding problems). I wrote my own code and used none of theirs.
- Memory formula: [FSRS-6](https://github.com/open-spaced-repetition/fsrs4anki/wiki/The-Algorithm), Open Spaced Repetition. The official [py-fsrs](https://github.com/open-spaced-repetition/py-fsrs) (MIT) is used only to compare results.
- Real users' parameters: published results of [srs-benchmark](https://github.com/open-spaced-repetition/srs-benchmark). The original file states no license, so it is not included here; only the computed mean and covariance are stored.
- Review records: test data of py-fsrs (MIT). Duolingo data: Settles and Meeder, 2016 (CC BY-NC 4.0), also not included here.

License: MIT
