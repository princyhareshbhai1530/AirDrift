# Five-minute video script (generated from results/REAL_UCI/)

Read at a natural pace (about 130 words per minute). Timings are cumulative. The slide numbers refer to `deliverables/DS8002_project_slides_Patel_Katepalli.pdf`. Each section notes which rubric item it serves.

**Slide 1, 0:00–0:35 (question and contribution, 2 pts).**
"Forecasting papers usually report one accuracy number, from one validation design. AirDrift asks when those design choices mislead us. We forecast PM2.5 one hour ahead at twelve Beijing stations, using 420,768 station-hours from the UCI repository. Hypothesis one: does random-week versus chronological validation change which model we pick, and does that matter on the same future period? Hypothesis two: does recent data help once sample size and season are held fixed? We compare four course methods: a persistence baseline, Ridge regression, a decision tree and k-nearest neighbours."

**Slide 2, 0:35–1:20 (technical work, part of the 4 pts).**
"Most of the work is making the evaluation trustworthy. Targets and lags come from exact station-and-timestamp joins, so a missing hour can never turn a one-hour forecast into a two-hour one. Splits use the target time, with a 25-hour purge at every boundary, because the 24-hour lag would otherwise share raw readings across splits. Imputation and scaling are fitted only on training rows. The July 2016 to February 2017 test period sits behind a code guard. It was opened exactly once, after we signed a freeze file. Automated tests check the joins, the purges and the guard, and one command reruns everything except that single test."

**Slide 3, 1:20–2:05 (methods and evidence).**
"In a fair comparison, every model sees the same 28,000 training rows and the same evaluation rows, over five seeds. Persistence wins on mean absolute error, at 10.20, ahead of Ridge at 10.41. But Ridge wins on RMSE. This is Bayes decision theory from the course. Absolute loss rewards the conditional median, and squared loss rewards the conditional mean. Ridge is fitted with squared loss, so it gains on spikes and loses a little on calm hours."

**Slide 4, 2:05–2:50 (H1 findings, 2 pts).**
"For H1 we pick six forecast origins. At each one, both protocols choose from the same 23 candidates. Both choices are then refit and scored on the identical next 28 days. The choices differed in 18 of 30 runs. Chronological validation looked more optimistic: its validation error was +1.65 below its future error, against -0.38 for random weeks. Yet on the common future, the two choices scored almost the same, 10.26 versus 10.32. The protocol changes the decision more than the outcome."

**Slide 5, 2:50–3:35 (H2 findings).**
"For H2, short windows hurt. A three-month window gives Ridge 10.88, against 9.40 with twelve months, and capping every window at the same size keeps that pattern. So it isn't only about data quantity. The three-month window covers October to December and is much more polluted than the evaluation period, but we can't isolate the cause. We then matched one-year samples exactly on station, month and time of day. Newer data helped Ridge by 0.53 but not k-NN. Pollutant levels also changed between those years, so we don't call this causal."

**Slide 6, 3:35–4:25 (unexpected result and the locked test).**
"k-NN was far behind, so we diagnosed it, using development data only and after the freeze. If k-NN predicts the hourly change instead of the level, its error drops from 16.16 to 10.49. It still doesn't beat persistence. The role of dimensionality is mixed: distances spread out with fewer inputs, but the error doesn't always follow. On the locked test, the frozen Ridge model was the only one to beat persistence: 10.12 versus 10.49. Its block-bootstrap interval, -0.59 to -0.15, excludes zero."

**Slide 7, 4:25–5:00 (clarity and significance).**
"Three takeaways. First, the validation protocol is part of model selection. Second, apparent recency effects need size and composition controls. Third, at a one-hour horizon, persistence is a strong baseline, and gains come from polluted, fast-changing hours. Our limits: one city, one horizon, and correlational evidence about distribution shift. Thank you."
