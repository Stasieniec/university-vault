---
type: lecture
course: 5204EPRM6Y
week: 5
lecture: 5
date: 2026-11-25
book_sections: ["Kästner Ch13: Planning for Operations", "Kästner Ch19: Testing and Experimenting in Production"]
topics:
  - "[[ML Monitoring]]"
  - "[[Data Drift]]"
  - "[[CI-CD]]"
  - "[[Development, Acceptance and Production Environments]]"
  - "[[GitFlow]]"
  - "[[Docker]]"
  - "[[MLOps]]"
status: draft
---

# EPRM-L05: Telemetry and CI/CD

> [!abstract] In short
> Once a model is deployed, two questions remain. How do you find out that it has stopped working, ideally before a user does? And how do you get the next change into production without someone deploying by hand? The first answer is **telemetry**: the system reports on itself through **logs**, **metrics**, **dashboards** and **alerts**, covering three layers: the **system** (is it up and fast?), the **data** (has the input or output distribution drifted?) and the **business** (is it still earning its keep?). ML needs this more than ordinary software because a drifting model fails silently: it keeps answering, just worse. The second answer is **CI/CD**: continuous integration checks every change automatically before it may merge into a long-living branch, and continuous deployment ships every accepted merge to the environment that branch points to.
>
> There is no written exam: this feeds Assignment 5 (adding complete metrics and dashboarding, due Tue 1 Dec) and the course project.

## Is it still working?

[[EPRM-L04 - Deployment Patterns|Week 4]] ended with a model behind an API and a training DAG that refreshes it. The deployment succeeded. Now what? Kemal Yesilbek opens with the question every team running a live system faces: **how will you learn that your system is failing, possibly silently?**

Three obvious answers, and why each falls short:

- **Check the logs or status every day.** Someone has to remember, and a problem that starts at 09:05 waits until tomorrow's check. Reading logs also only shows what someone thought to log.
- **Send a mock request every hour.** This tells you the API answers, like the `/health` endpoint from week 4. It cannot tell you whether the answers are still any good.
- **Users will reach out.** By then the damage is done, and most users never complain: they just leave.

All three are **reactive**: no complaints means no problem, checks are casual or manual, and nobody has a deep picture of what normal operation looks like. The alternative is **proactive** monitoring: the system captures errors and abnormal activity itself, and engineers are alerted immediately.

## Why ML systems need telemetry

**Telemetry** is the data a running system produces about its own behaviour so that people (or other systems) can observe it from outside. Kästner's word for the same goal is **observability** ([[EPRM-Book Ch13 - Planning for Operations]]). Yesilbek gives four reasons ML systems need it:

- **Reactive is too late.** Hearing about a failure from users is a terrible user experience, and important systems cannot be down for long.
- **ML may fail silently.** A crash is loud: an exception, a 500, a dead container. A model whose input data has **drifted** away from its training data crashes nothing. It keeps returning predictions with status 200, and they are quietly getting worse. Drift goes unnoticed until it is too late. See [[Data Drift]].
- **The world is dynamic.** When the world changes, the data changes: a new payment method, a pandemic, a competitor's launch. Systems and infrastructure you depend on will have downtime. And the problem the model solves may shrink or disappear over time.
- **Deploy and forget.** Engineering teams have to keep building new things. They can only do that if they can deploy, move on, and trust that an alert will come in when something needs them.

That last point is the practical goal: telemetry is what lets a team stop watching a system without losing track of it. See [[ML Monitoring]].

## The telemetry toolbox

Four tools, each building on the one before: **logs** record what happened, **metrics** summarise it as numbers, **dashboards** show the numbers, **alerts** tell someone when the numbers look bad.

### Logs

A **log** is text describing what the program is about to do or has done, one entry per operation. It may carry data (metadata, a user ID, a run ID) and is usually kept raw, for later analysis or debugging. Every entry has a **level** that says how serious it is. Python's standard `logging` module defines five:

| Level | Value | Meaning |
|---|---|---|
| `DEBUG` | 10 | Detailed information, usually only of interest when diagnosing a problem |
| `INFO` | 20 | Confirmation that things are working as expected |
| `WARNING` | 30 | Something unexpected happened, or a problem may come soon (e.g. disk space low); the software still works |
| `ERROR` | 40 | A more serious problem: the software could not perform some function |
| `CRITICAL` | 50 | A serious error: the program itself may be unable to continue |

A logger is configured with a minimum level, so the same code can be chatty in development (`DEBUG`) and quiet in production (`INFO` or `WARNING`) without editing it.

The lecture's example is the model-loading function of the course API from week 4:

```python
logger = logging.getLogger(__name__)

@cache
def get_model() -> Model:
    logger.debug(f"Setting MLFlow Tracing URI to {run_config.mlflow_tracking_uri}.")
    mlflow.set_tracking_uri(run_config.mlflow_tracking_uri)
    run_id = get_latest_run_id(run_config.run_name)
    logger.info(f"Loading model with run id {run_id}")
    model = Model()
    model.load_model_from_mlflow(run_id)
    logger.info(f"Model loaded from with run id {run_id}")
    return model
```

The tracking URI is a detail only useful when debugging, so it is `DEBUG`. Which [[MLflow]] run the model came from is exactly what you want to find in production when predictions change, so it is `INFO`.

**Logging 101**, the lecture's three rules:

- **Do not use `print`.** A print has no level, no timestamp, no logger name, and cannot be filtered or redirected by configuration. Kästner treats print statements as the simplest form of logging; the lecture rules them out for real code.
- **Do not log sensitive information.** Logs get copied to central systems, kept for a long time and read by many people. Passwords, tokens and personal data do not belong in them.
- **Log operations, not every single line.** "Model loaded from run X" is useful; a line per loop iteration buries the useful entries and costs storage.

**Log aggregator.** A system with many services, each with several running copies, writes logs in many places. A **log aggregator** collects or receives the logs from all applications into one database, where they can be searched and analysed together (Kästner names LogStash, Fluentd and Loki).

### Metrics

Logs are (semi-)structured text. A **metric** is a number recorded at a higher level: instead of a line per request, a count of requests. Metrics are for information that cannot be calculated from logs, or would be too complex to. Looking at the metrics should give engineers a good and confident view of the state of the system.

The lecture uses Prometheus's three basic metric types:

> [!definition] Metric types
> - **Counter:** monotonically increasing (it only goes up, or resets to zero on restart). E.g. number of requests, number of rows processed.
> - **Gauge:** a number that can go up or down. E.g. CPU utilisation, PSI.
> - **Histogram:** numeric values sorted into bins. E.g. latency, predicted probabilities.

Why the type matters: each answers a different question.

- A **counter**'s raw value ("12,481 requests since start") means little. What you look at is its **rate**: requests per second over the last minute. Because it only goes up, a restart is easy to detect and does not corrupt the rate.
- A **gauge** is read as its current value: memory in use now, queue length now.
- A **histogram** keeps the **distribution**. For latency that matters because an average hides the slow tail: if 95% of requests take 50 ms and 5% take 4 s, the average looks fine while one user in twenty waits. From a histogram you can read percentiles (the 95th percentile latency). For predicted probabilities, the histogram shows the shape of the model's output, which is how an output shift becomes visible.

**PSI**, the slide's gauge example, is the **population stability index**, a common number for how far a feature's current distribution has moved from its training distribution (the formula is in [[Data Drift]]). It goes up and down as data shifts, so it is a gauge.

**Time-series database.** Metrics are collected in a **time-series database** (TSDB): a database built for values indexed by time. Its query language and storage are designed for questions about time ("the rate over the last 5 minutes", "compared with yesterday"), which is what metric questions almost always are.

### Dashboards

A **dashboard** visualises metrics. A good one is intuitive: **a single look should be enough to grasp the status of the system**.

Monitoring dashboards usually differ from business intelligence dashboards:

| | Engineering dashboard | Business dashboard |
|---|---|---|
| Information | low-level | high-level |
| About | the system | operations or business |
| Visualisation | complex is fine | avoid complex calculations and charts |

The lecture's example engineering dashboard (Grafana) shows requests per server, CPU and memory, page-load time as percentiles, and logins compared with an hour earlier. The dashboarding tool stores nothing itself: it queries the metric store and draws the results.

### Alerts

An **alert** notifies the responsible team or engineer of a potential issue. Not all alerts are equal: some are **warnings**, some are **critical**, and some are **false positives** (nothing was wrong) while others are true positives.

Alerts go out by any channel, most often **email**, **instant messaging**, **SMS** or a **phone call**. The channel should match the severity: a warning can wait in a chat channel, a production outage at 03:00 needs a phone call.

They are handled by an **alert manager**, which:

- **fires** alerts when a rule's condition holds;
- lets users **manage** them: silence one (during planned maintenance, say) or mark it resolved;
- **escalates** an alert nobody responds to, to the next person or a wider group.

> [!warning] Alert fatigue
> Too many alerts and people start ignoring them, including the real ones. Too few and issues go uncaptured. A common rule from site reliability practice (outside the slides): only alert on something a person has to act on.

### How the pieces fit: Prometheus

The lecture's reference architecture is **Prometheus**, an open-source monitoring system and time-series database (the course repository's `infra/` folder has its configuration):

```mermaid
flowchart LR
  T["Jobs and exporters<br/>(Prometheus targets)"] -->|metrics pulled| R
  S[Short-lived jobs] -->|push metrics at exit| PG[Pushgateway]
  PG -->|metrics pulled| R
  SD["Service discovery<br/>(Kubernetes, file_sd)"] -.->|which targets exist| R
  subgraph PS[Prometheus server]
    R[Retrieval] --> DB[(TSDB)]
    DB --> H[HTTP server]
  end
  H -->|push alerts| AM[Alertmanager]
  AM -->|notify| N[PagerDuty, email, ...]
  V["Grafana, Prometheus web UI,<br/>API clients"] -->|PromQL queries| H
```

How to read it:

- Prometheus **pulls** (scrapes): every few seconds it requests the current metric values from each **target**, a service that exposes its metrics over HTTP. Kästner contrasts this with **push** designs such as statsd, where services send metrics to a server ([[EPRM-Book Ch13 - Planning for Operations]]).
- A **short-lived job** (a batch task that runs and exits, like an [[Apache Airflow]] task) may be gone before the next scrape. So it **pushes** its metrics at exit to the **Pushgateway**, which holds them for Prometheus to pull.
- **Service discovery** tells Prometheus which targets exist, for example by asking Kubernetes which containers are running.
- Scraped values go into the **TSDB** on the node's disk.
- **PromQL** is Prometheus's query language. Grafana dashboards are PromQL queries drawn as charts.
- Alert rules are evaluated by Prometheus; firing alerts are **pushed** to **Alertmanager**, which deduplicates them and notifies people (PagerDuty is an on-call paging service).

So in the toolbox: Prometheus is the metric collector and TSDB, Grafana the dashboard, Alertmanager the alert manager. Logs travel separately, to a log aggregator.

## How much telemetry do you need?

**It depends on criticality.**

- A **low-impact pipeline**, such as one that generates an insignificant quarterly report, may need only basic system and drift monitoring.
- A **mission-critical system** needs everything, in detail, plus an **incident response plan** (what to do, and who does it, when something goes wrong; Kästner's version is in [[EPRM-Book Ch13 - Planning for Operations]]) and a **24-hour on-call rota**.

The slide backs this with a 2025 maturity model for ML pipelines (arXiv 2502.15758), in which monitoring becomes a requirement only from the third of five maturity levels:

| | Minimal requirement | Full requirement | Levels 1 to 5 |
|---|---|---|---|
| Repeatability | pipeline partially automated | pipeline fully automated | none, none, minimal, full, full |
| Monitoring | ML performance monitored | ML performance, feature drift and metrics monitored | none, none, minimal, minimal, full |

The paper's reasoning: ML systems have many points of failure, so key indicators must be monitored to see performance degrade.

## What to monitor

Three layers, from the machine up to the money.

**System monitoring** watches the infrastructure and the general system, with no application or data logic. It is the same for an ML service as for any web service.

- **Infrastructure:** CPU and memory utilisation, latency.
- **Application:** request count, error codes (how many 4xx and 5xx responses), uptime.
- **Configuration:** the model version being served, environment-specific settings.

Logging the model version as telemetry is what lets you tie a change in behaviour to a deployment: if errors rise at 14:02 and the model version changed at 14:01, you know where to look. This matters after week 4's hot reload, when the model can change without the service restarting.

**Data monitoring** watches the input and output data, including the model's predictions. It is mostly about **drift detection**, and it is where the silent errors happen.

- **Input data:** characteristics of the raw data: number of rows, data size, cardinality (how many distinct values a column has), distribution, data quality checks (missing values, values out of range, wrong types).
- **Features:** distribution shift, comparing the features the model sees now with those it was trained on.
- **Output:** probability shift and output distribution shift. If a fraud model that used to flag 1% of transactions now flags 6%, either fraud has exploded or something upstream changed.

A drop in row count catches a broken upstream pipeline; a feature shift catches a changed world or a changed upstream encoding; an output shift catches both, even when you cannot say which feature caused it. None of these needs labels, which is why they are the first line of defence: the true outcome often arrives weeks later, if ever.

**Business monitoring** watches the KPIs (key performance indicators) and proxies for whether the system succeeds at its purpose.

- **Business KPIs:** money, and use-case specific KPIs (conversions, fraud losses, time saved).
- **Model performance:** predictive performance (accuracy, precision, recall) on production data, which needs the correct answers. Kästner's ways of getting them (wait and see, label a sample, ask or watch users) are in [[EPRM-Book Ch19 - Testing and Experimenting in Production]].
- **A/B tests:** the results of experiments comparing variants on real users, also in Ch19.

| | System | Data | Business |
|---|---|---|---|
| Question | Is it up and fast? | Is it seeing what it was trained for? | Is it doing its job? |
| Catches | crashes, overload, bad deployments | drift, broken upstream data | slow value loss, a model that works but does not help |

## CI/CD: changes without manual deployments

The second half of the lecture turns from watching a deployed system to changing it.

### Recap: environments and GitFlow

[[EPRM-L03 - Containerization and Software Engineering Processes|Week 3]] set up the frame. There are three layered environments with the same tech stack ([[Development, Acceptance and Production Environments]]); only production is live and has users, and it runs at larger scale.

```mermaid
flowchart LR
  L[Your laptop] -->|work directly| D[Dev]
  L -->|merged code| CD((CD))
  CD --> A["Acc<br/>(production replica)"]
  CD --> P["Prod<br/>(live, at scale)"]
  P <--> U[Users]
```

You work against Dev directly, but code reaches Acc and Prod only through continuous deployment. [[GitFlow]] decides what goes where: two long-living branches, **main** pointing to Prod and **develop** to Acc, so the state of each branch is the state of its environment. Feature branches carry new features, refactoring and bug fixes. **Merging into main and develop is protected, and a merge triggers CD against the target environment.**

This lecture fills in what "protected" checks and what "triggers CD" does.

### Back then and now

| Back then | Now |
|---|---|
| Developers merged bluntly | Merge automatically |
| Release cycles, release days | Release as we code |
| Manual quality control | Automatic quality control |
| Manual deployments | Automatic deployments |

On a release day, weeks of everyone's changes met for the first time. Conflicts and bugs surfaced all at once, quality control was a person clicking through, and a person deployed by following a list of steps. The modern answer is **CI** (continuous integration) and **CD** (continuous deployment). See [[CI-CD]].

### CI: continuous integration

> [!definition] Continuous integration
> Integrating (merging) each change into the long-living branches, checking automatically whether the new code integrates with the existing code: are there conflicts (the git provider detects these), and does it pass the quality checks? **A code change is rejected if it does not pass CI.**

Most CI pipelines include:

- **The full test suite:** [[Unit Testing|unit tests]] and [[Integration Testing|integration tests]] (week 3's Docker Compose setup, whose exit code fails the pipeline when a test fails).
- **Building the Docker image or package:** if it does not build on a clean machine, it does not merge.
- **Formatting checks:** the code follows the agreed formatter and linter rules, so reviews can focus on the logic.
- **Security checks:** for example scanning dependencies for known vulnerabilities and the code for committed secrets.
- **Other standards checks** the team agreed on (test coverage, type checks).

Kästner's framing ([[EPRM-Book Ch13 - Planning for Operations]]): CI runs on a dedicated machine that downloads the code fresh after every change, so each version must build independently, not just on the developer's machine, and nobody can "forget" a dependency or skip the tests in a rush.

How "rejected" is enforced (from GitHub's documentation, outside the slides): the protected branch is configured to require the CI checks to pass, and an approved review, before the merge button works. That is the mechanism behind week 3's "merging to main and develop is protected".

### CD: continuous deployment

> [!definition] Continuous deployment
> Automating deployments: any time code is accepted and merged into a long-living branch that targets an environment, deployment to that environment is triggered automatically. Passing CI is a prerequisite. We do not want to deploy manually.

Most CD pipelines have two steps: **build the Docker image** and **deploy it directly** to the target environment. Kästner spells out what "deploy" hides: push the image to a registry, start new containers from it, switch network traffic to them, shut down the old ones, and keep every version so a bad release can be rolled back by switching to the previous image.

A naming point outside the slides: "CD" also stands for **continuous delivery**, where every change that passes CI is ready to deploy but a person presses the button for production. The lecture means continuous deployment: no button.

Put together with GitFlow:

```mermaid
flowchart LR
  F[feature branch] -->|pull request| C1{CI}
  C1 -->|fail| X[change rejected]
  C1 -->|pass and approved| DV[develop]
  DV -->|CD| ACC[Acc]
  DV -->|release pull request| C2{CI}
  C2 -->|pass and approved| M[main]
  M -->|CD| PRD[Prod]
```

### Someone has to run the pipelines

The slide title crosses out "It is just someone else's computer" and writes "the Cloud" over it: CI/CD pipelines are scripts, and scripts run on some machine. **We need to build the pipelines, and we need to run them.** The course uses **GitHub Actions**, GitHub's built-in CI/CD service, whose runs for the course repository are public at `github.com/kemalty/uva-mlprod-code/actions`.

How GitHub Actions is organised (from its documentation, outside the slides): a **workflow** is a YAML file in `.github/workflows/`; it is triggered by **events** such as a push or a pull request into a given branch; it contains **jobs** that run on **runners**, fresh virtual machines GitHub provides; each job is a list of **steps**, either shell commands or reusable actions. A minimal CI workflow, as an illustration:

```yaml
# .github/workflows/ci.yml
name: ci
on:
  pull_request:
    branches: [develop, main]   # run on every PR into a protected branch
jobs:
  checks:
    runs-on: ubuntu-latest      # a fresh machine each time
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - run: pip install -r requirements.txt
      - run: ruff check .       # formatting and lint
      - run: pytest tests/unit  # tests
      - run: docker build -t app -f infra/Dockerfile .  # the image must build
```

A CD workflow looks the same but triggers on `push` to `develop` or `main` (a merge is a push) and ends with build, push and deploy steps for the matching environment.

## How the two halves connect

CI/CD makes deploying cheap, so teams deploy often. Telemetry is what makes that safe: after each deployment, the model version gauge changes and the dashboards show whether latency, errors, input distributions and KPIs stayed where they were. Kästner's **canary release** joins them explicitly: CD rolls the new version out to a small share of users, telemetry compares it with the old one, and the rollout continues or reverts automatically ([[EPRM-Book Ch19 - Testing and Experimenting in Production]]). Together they close the operate and monitor end of the [[MLOps]] loop from [[EPRM-L01 - Data Roles, ML Lifecycle, Clean Code and Unit Testing|week 1]]: what monitoring finds feeds the next change, and CI/CD carries that change back to production.

## What to be able to do

- Explain why reactive checks miss problems in an ML system, and give the four reasons for telemetry, especially silent failure through drift.
- Describe logs, metrics, dashboards and alerts: what each is for and where each is collected (log aggregator, time-series database, dashboarding tool, alert manager).
- Pick log levels, and apply the three logging rules.
- Define counter, gauge and histogram, and choose the right type for a quantity.
- Tell an engineering dashboard from a business dashboard.
- Explain alert severity, false positives, alert managers and alert fatigue.
- Read the Prometheus architecture: pull scraping, Pushgateway, TSDB, PromQL, Alertmanager, Grafana.
- Scale monitoring to a system's criticality.
- List what system, data and business monitoring each cover, and say which one catches silent failures.
- Explain CI and CD, what their pipelines usually contain, and how they plug into GitFlow and Dev, Acc, Prod.

## Exam questions

> [!exam]- Your fraud API has been live for three months. Each day someone checks the logs, a script sends a mock request every hour, and support forwards user complaints. Why is this not enough for an ML system, and what would a proactive setup do instead?
> **Key points:** these checks are reactive and slow; a mock request only shows the service answers, not that predictions are good; ML fails silently, drift causes no crash; the world and dependent systems change; proactive: capture errors and abnormal activity, alert engineers immediately, so teams can deploy and forget.
>
> All three checks are reactive: they assume no complaints means no problem, rely on manual or casual checks, and give no deep picture of normal operation. A problem can run for a day before the log check, and users usually leave before they complain, which is a terrible user experience for a system that should not be down long. The hourly mock request proves the API answers, which catches crashes, but an ML model fails silently: when input data drifts away from the training data the API still returns predictions with status 200, only worse ones, and nothing in the logs says so. The world keeps changing (new payment methods, new fraud patterns), and systems the API depends on will have downtime. A proactive setup instruments the system so it reports errors and abnormal activity itself, through logs and metrics on the system, the data and the business, shows them on dashboards, and alerts engineers immediately when something looks wrong. That also lets the team move on to new work and trust that an alert will call them back.

> [!exam]- Name the four tools of telemetry. For each, say what it is for and what usually collects or handles it.
> **Key points:** logs: text per operation, raw, for debugging, collected by a log aggregator; metrics: high-level numbers for what logs cannot easily give, stored in a time-series database; dashboards: visualise metrics so one look gives the status; alerts: notify the responsible people, handled by an alert manager.
>
> Logs are text entries describing what the program will do or has done, one per operation, possibly with data such as a run ID; they are kept raw for later analysis and debugging, and a log aggregator collects them from all applications into one place. Metrics are numbers recorded at a higher level (counters, gauges, histograms) for information that cannot be computed from logs or would be too complex to; a time-series database such as Prometheus collects them, since its storage and query language are built for questions over time. Dashboards visualise metrics; a good one shows the state of the system at a glance, and the tool (such as Grafana) queries the metric store. Alerts notify the responsible team about a potential issue by email, messaging, SMS or phone; an alert manager fires them, lets people silence or resolve them, and escalates unanswered ones.

> [!exam]- Which metric type (counter, gauge or histogram) would you use for each of: requests served, current memory use, prediction latency, the PSI of a feature, predicted probabilities? Explain why.
> **Key points:** counter only increases, read as a rate: requests; gauge goes up and down, read as current value: memory, PSI; histogram bins values to keep the distribution: latency, probabilities; averages hide the slow tail; output distribution shows output shift.
>
> Requests served is a counter: it only increases, and what you look at is its rate, such as requests per second. Current memory use is a gauge, a value that can go up or down and is read as it is now. The PSI of a feature, which measures how far its distribution has moved from training, is also a gauge, since it rises and falls as data shifts. Prediction latency is a histogram: values are sorted into bins so the whole distribution is kept, and percentiles such as the 95th can be read off; an average would hide a slow tail affecting a minority of requests. Predicted probabilities are a histogram too: the shape of the output distribution is what reveals a probability or output shift.

> [!exam]- Describe system, data and business monitoring for an ML service, with examples. Which of the three would notice a model degrading because its input data drifted?
> **Key points:** system: infrastructure (CPU, memory, latency), application (request count, error codes, uptime), configuration (model version, environment); data: input characteristics (rows, size, cardinality, distribution, quality), feature distribution shift, output and probability shift; business: KPIs, predictive performance, A/B results; drift is caught by data monitoring, where silent errors happen, without needing labels.
>
> System monitoring covers the infrastructure and the general system without any application or data logic: CPU and memory utilisation and latency; request counts, error codes and uptime; and configuration such as the served model version and environment settings, so behaviour changes can be tied to deployments. Data monitoring covers the input and output data, including the model's predictions, and is mostly drift detection: the number of rows and data size, cardinality and distributions, data quality checks, shifts in feature distributions against training, and shifts in the predicted probabilities and output distribution. Business monitoring covers whether the system succeeds at its purpose: business KPIs, the model's predictive performance on production data, and A/B test results. Drift is caught by data monitoring: the system layer looks healthy because nothing crashes, and business metrics react late or need labels that arrive weeks later, while feature and output distributions change as soon as the data does.

> [!exam]- What is alert fatigue, and how do severity levels and an alert manager help avoid it?
> **Key points:** too many alerts get ignored, too few miss issues; alerts differ: warnings, critical, false and true positives; channel matches severity; alert manager fires, lets users silence and resolve, escalates; alert only on what needs action.
>
> Alert fatigue is what happens when a team gets so many alerts that it stops paying attention, so real problems are missed among the noise; the opposite failure, too few alerts, leaves issues uncaptured. Alerts are not equal: some are warnings, some are critical, and some turn out to be false positives. Giving each alert a severity lets the channel match it, so a warning lands in email or chat while a critical production outage triggers an SMS or phone call. An alert manager handles alerts centrally: it fires them when a rule holds, lets people silence them (during maintenance) or resolve them, and escalates alerts nobody acts on. A common rule from practice, beyond the lecture: only alert on what a person has to act on.

> [!exam]- How much telemetry does a system need? Compare a pipeline that produces an internal quarterly report with a mission-critical fraud detection service.
> **Key points:** depends on criticality; low-impact: basic system and drift monitoring; mission-critical: everything, in detail, incident response plan, 24h on-call rota; maturity models make monitoring a requirement only at higher levels.
>
> The amount of telemetry depends on how critical the system is. A low-impact pipeline, such as one generating an insignificant quarterly report, can do with basic system monitoring (did the job run, did it fail) and basic drift monitoring on its data; if it breaks, a day's delay hurts nobody. A mission-critical fraud service needs everything, in detail: system, data and business metrics, dashboards and alerts, plus an incident response plan saying what to do and who to call when something goes wrong, and a 24-hour on-call rota so someone can respond at night. The maturity model cited in the lecture reflects the same idea: monitoring of ML performance is required from the middle maturity level, and full monitoring of performance, feature drift and metrics only at the highest.

> [!exam]- Explain continuous integration and continuous deployment, what their pipelines usually contain, and how they work with GitFlow and the Dev, Acc and Prod environments.
> **Key points:** CI checks every change before it merges into a long-living branch: conflicts, full test suite, image or package build, formatting, security and other standards; failing CI rejects the change; CD deploys automatically when code merges into a branch that targets an environment, with CI as prerequisite: build the Docker image, deploy; develop to Acc, main to Prod; replaces release days and manual deployments.
>
> Continuous integration automatically checks whether a change can be integrated into a long-living branch: the git provider detects conflicts, and a pipeline runs the full test suite (unit and integration), builds the Docker image or package, and runs formatting, security and other standards checks. If CI fails, the change is rejected. Continuous deployment then automates deployment: whenever code is merged into a long-living branch that targets an environment, the pipeline builds the Docker image and deploys it there, with passing CI as a prerequisite, so nobody deploys by hand. With GitFlow, feature branches are merged into develop through pull requests that must pass CI and review; the merge deploys to acceptance, a replica of production. A release is merged from develop into main, again through CI, and that merge deploys to production. This replaces release days with blunt merges, manual quality control and manual deployments, with small changes released as they are written. Someone still has to build and run the pipelines; the course uses GitHub Actions.

## Flashcards

> [!card]- What question opens the telemetry part of EPRM week 5?
> How will you learn that your system is (silently) failing?

> [!card]- Why does an hourly mock request not show that an ML API works?
> It shows the API answers, not that its predictions are still good.

> [!card]- What characterises reactive monitoring?
> No complaints means no problem; casual manual checks; no understanding of normal operation.

> [!card]- What characterises proactive monitoring?
> Errors and abnormal activity are captured, and engineers are alerted immediately.

> [!card]- Why can an ML system fail silently?
> Drift degrades predictions without any crash or error.

> [!card]- What does "deploy and forget" mean in the case for telemetry?
> Teams deploy and move on to new work until an alert calls them back.

> [!card]- Give two ways a dynamic world affects a deployed model.
> Data changes with the world; dependent systems go down; the problem may shrink or vanish.

> [!card]- What are the four tools of telemetry?
> Logs, metrics, dashboards, alerts.

> [!card]- What is a log?
> Text describing an operation the program will do or did, kept raw for analysis.

> [!card]- What are Python's five logging levels, from least to most severe?
> DEBUG, INFO, WARNING, ERROR, CRITICAL.

> [!card]- Which log level means "things are working as expected"?
> INFO.

> [!card]- Which log level means something unexpected happened but the software still works?
> WARNING.

> [!card]- Why not use print for logging?
> No level, timestamp or source, and it cannot be filtered or routed by configuration.

> [!card]- Why should logs never contain sensitive information?
> Logs are copied to central systems, kept long and read by many.

> [!card]- What does a log aggregator do?
> Collects logs from all applications into one place for analysis.

> [!card]- When should you record a metric instead of relying on logs?
> When the information cannot be calculated from logs, or would be too complex to.

> [!card]- What is a counter metric?
> A monotonically increasing number, such as requests served.

> [!card]- What is a gauge metric?
> A number that can go up or down, such as CPU utilisation.

> [!card]- What is a histogram metric?
> Numeric values sorted into bins, such as latency.

> [!card]- How do you usually read a counter?
> As a rate over time, such as requests per second.

> [!card]- Why record latency as a histogram instead of an average?
> The average hides a slow tail; a histogram gives percentiles.

> [!card]- What does PSI stand for in drift monitoring?
> Population stability index.

> [!card]- Why is PSI a gauge?
> It rises and falls as the data distribution shifts.

> [!card]- Why are metrics stored in a time-series database?
> Its storage and query language are built for time-indexed questions.

> [!card]- What makes a good dashboard?
> One look is enough to grasp the status of the system.

> [!card]- How does an engineering dashboard differ from a business dashboard?
> Low-level, system-related, complex visuals allowed; business ones are high-level and simple.

> [!card]- What four channels are most used for alerts?
> Email, instant messaging, SMS, phone call.

> [!card]- What does an alert manager do?
> Fires alerts, lets users silence or resolve them, escalates them.

> [!card]- What is alert fatigue?
> So many alerts that people ignore them, including real ones.

> [!card]- What is the risk of too few alerts?
> Issues go uncaptured.

> [!card]- Does Prometheus pull or push metrics from its targets?
> It pulls (scrapes) them.

> [!card]- Why does Prometheus have a Pushgateway?
> Short-lived jobs may exit before a scrape, so they push metrics there.

> [!card]- What is PromQL?
> Prometheus's query language, used by dashboards such as Grafana.

> [!card]- Which Prometheus component sends notifications such as email or PagerDuty?
> Alertmanager.

> [!card]- What decides how much telemetry a system needs?
> Its criticality.

> [!card]- What does a mission-critical ML system need beyond full monitoring?
> An incident response plan and a 24-hour on-call rota.

> [!card]- What does system monitoring cover?
> Infrastructure, application and configuration, with no application or data logic.

> [!card]- Why monitor the served model version?
> To tie a change in behaviour to a deployment.

> [!card]- What does data monitoring cover?
> Input data, feature distributions and model output, mainly for drift.

> [!card]- Which monitoring layer is where silent errors happen?
> Data monitoring.

> [!card]- Name three input-data characteristics to monitor.
> Row count or size, cardinality, distribution, data quality.

> [!card]- Why is data monitoring the first line of defence against drift?
> It needs no labels, which often arrive late or never.

> [!card]- What does business monitoring cover?
> Business KPIs, predictive performance, A/B test results.

> [!card]- What problems did release days cause?
> Many changes met at once: conflicts and bugs surfaced together, quality control and deployment were manual.

> [!card]- What does CI stand for, and what does it do?
> Continuous integration: automatically checks each change before it merges into a long-living branch.

> [!card]- What happens to a change that fails CI?
> It is rejected.

> [!card]- What does a typical CI pipeline run?
> Full test suite, image or package build, formatting, security and standards checks.

> [!card]- What does CD stand for in EPRM, and what does it do?
> Continuous deployment: automatically deploys merged code to the branch's environment.

> [!card]- What is the prerequisite for continuous deployment?
> Passing CI.

> [!card]- What are the two usual steps of a CD pipeline?
> Build the Docker image, deploy it.

> [!card]- How does continuous delivery differ from continuous deployment?
> Delivery keeps every change deployable but a person triggers production; deployment is automatic.

> [!card]- In GitFlow with CD, where does a merge into develop deploy?
> To acceptance.

> [!card]- In GitFlow with CD, where does a merge into main deploy?
> To production.

> [!card]- Which CI/CD service does the EPRM course use?
> GitHub Actions.

> [!card]- In GitHub Actions, what is a workflow?
> A YAML file in .github/workflows triggered by events such as a pull request.

> [!card]- Why does frequent deployment through CD make telemetry more important?
> Each deployment can change behaviour, and telemetry shows whether it did.

## Links

- **Course:** [[EPRM - Overview|Course overview]]
- **Previous lecture:** [[EPRM-L04 - Deployment Patterns]] (the API and the training DAG being monitored here, `/health`, hot reload)
- **Earlier material this builds on:** [[EPRM-L03 - Containerization and Software Engineering Processes]] (Dev, Acc, Prod; GitFlow; pull requests; integration tests in Compose) · [[EPRM-L01 - Data Roles, ML Lifecycle, Clean Code and Unit Testing]] (the MLOps loop, operations as maintenance, monitoring and firefighting)
- **Reading notes:** [[EPRM-Book Ch13 - Planning for Operations]] · [[EPRM-Book Ch19 - Testing and Experimenting in Production]]
- **Concepts:** [[ML Monitoring]] · [[Data Drift]] · [[CI-CD]] · [[Development, Acceptance and Production Environments]] · [[GitFlow]] · [[Unit Testing]] · [[Integration Testing]] · [[Docker]] · [[MLflow]] · [[Apache Airflow]] · [[MLOps]]
- **Source:** lecture slides, "Week 5: Telemetry & CI/CD", Kemal T. Yesilbek, 25 November 2026. The deck has no speaker notes, and the two live coding parts were not recorded, so this note covers neither. The logging code is from the slides. Slide references: Python logging levels, https://docs.python.org/3/library/logging.html#logging-levels; Prometheus metric types and architecture, https://prometheus.io/docs/concepts/metric_types/, https://prometheus.io/docs/introduction/overview/; maturity table, https://arxiv.org/html/2502.15758v1; course pipelines, https://github.com/kemalty/uva-mlprod-code/actions.
- **Readings:** the Canvas "Week 5: Readings" page could not be checked. Christian Kästner, *Machine Learning in Production*, Chapters 13 and 19, were chosen as the chapters matching this lecture, not confirmed as the assigned readings: https://mlip-cmu.github.io/book/13-planning-for-operations.html, https://mlip-cmu.github.io/book/19-testing-and-experimenting-in-production.html.
- **Further (used for the additions marked as outside the slides):** GitHub Actions documentation, https://docs.github.com/en/actions; GitHub protected branches, https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches.
