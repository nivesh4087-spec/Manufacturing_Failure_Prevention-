# Novella presentation speaker script

Read the paragraphs aloud. The italic lines tell you what to show on screen. The headings follow the 11-slide Novella presentation.

## 1 Predictive maintenance for ceiling fan production

We built a tool that takes readings from a machine and tells us how likely that machine is to be in a failure condition. It also shows which readings pushed the estimate up or down. For Novella, the idea is to help the maintenance team decide which equipment deserves a closer look.

## 2 The problem Novella asked us to address

If a machine stops on a production line, people may have to pause work while someone checks and repairs it. Novella's brief asks how we could spot risky conditions earlier and explain why the system raised a flag. We started with AI4I, the public dataset named in the brief. It contains simulated machine readings and records of which readings were marked as failures.

## 3 What we built

You can type one machine reading into the dashboard or upload a spreadsheet saved as a CSV file. For each reading, the system gives a failure probability, a risk score out of 100, and a review flag if it reaches the current 50 percent cutoff. The probability is the model's estimate. The risk score turns that estimate into a number we can use to compare readings. The dashboard also shows recorded failures, missed failures, and false alarms.

## 4 How we trained it

We checked 10,000 readings and kept only information that would be available when making a prediction. We used 7,000 readings to teach the models, 1,500 to pick the best model, and the last 1,500 to check how it performed on examples it had never seen. Only 339 of the 10,000 readings were marked as failures, so we gave failures more weight during training. That helped the models pay attention to the uncommon cases we care about.

## 5 What the model looks at

It uses the product type, the air temperature around the machine, the temperature of the process, how fast the machine is turning, how hard it is turning, and how long the tool has been used. We also calculate useful combinations. For example, the gap between the two temperatures tells us something different from either temperature alone. Looking at turning force and speed together gives us an estimate of mechanical power.

## 6 Which model we chose and how well it worked

We chose **Random Forest**. Think of it as a group of decision trees. Each tree asks a series of questions about the readings, and the model combines their answers. We tested it against another model called HistGradientBoosting. Random Forest scored better on the validation set when we considered both how many failures it caught and how often its alerts were right. We then adjusted its probability estimates using training data before checking the final result on the held-out set.

*Point to the confusion matrix, then the dot on the precision–recall graph.*

On the 1,500 test readings, there were **51 recorded failures**. The model caught **46**, missed **5**, and raised **4 false alarms**. So about **92 percent of its alerts were right**, and it caught about **90 percent of the recorded failures**. The curve shows what happens when we move the alert cutoff. A lower cutoff can catch more failures while giving the team more alerts to review.

## 7 How the explanation works

The explanation method is called **SHAP**. It starts from a reference estimate and shows how much each input pushed this prediction up or down. The bars on the individual chart show direction and size. The feature-importance chart summarizes how much each input moved the estimate across a sample of failed and normal readings. These graphs explain the model's reasoning. The technician still checks the machine to confirm what happened.

## 8 What to show in the live demo

*Enter the first reading, click **Estimate failure risk**, then click **Edit sensor readings** and submit the second.*

| Input | Low-risk reading | Flagged reading |
| --- | ---: | ---: |
| Air temperature (K) | 301.5 | 302.7 |
| Process temperature (K) | 309.8 | 311.1 |
| Rotational speed (rpm) | 1549 | 1297 |
| Torque (Nm) | 38.5 | 60.7 |
| Tool wear (min) | 81 | 125 |
| Product type | L | M |

The first reading comes out at **0.04 percent**. With the second reading, the estimate rises to **94.12 percent** and the dashboard flags it for review. In the explanation graph, the two biggest pushes upward came from air temperature and torque. The prediction at the top changes with what I submit. The counts farther down describe the whole test set, so they stay the same while I change one reading.

*If there is time, use **Score a CSV** to show batch scoring or select a dashboard row to open its explanation.*

## 9 Why this would be useful to Novella

A technician can check one reading and see what to look into first. A maintenance planner can upload a shift's readings and sort them so the highest-risk ones get attention first. The dashboard shows the limits too. For example, it lets us open the missed failures and see where the model's alerts need improvement.

## 10 How we would try it at Novella

We would start with one station and match its sensor readings to maintenance records and breakdown times. We would run the tool alongside the team's normal checks and measure how much warning it gives, how many failures it misses, and how much time staff spend reviewing alerts. Today's numbers come from simulated data. A trial would tell us whether the alerts are useful on Novella's equipment.

## 11 What we are asking for

We would like Novella to suggest one station, connect us with the person who maintains it, and share a small set of timestamped sensor and failure records. That would let us agree on how much warning is useful and test whether the model can provide it.

## If someone asks about the brief

**Did we finish everything in the brief?** We built the prediction, explanation, and dashboard workflow. The brief also names XGBoost, and that comparison is still open. The demo results are for the model we actually trained and evaluated.

**Does the equipment table show broken ceiling fans?** It shows simulated machine readings marked as failed in AI4I. The proposed Novella trial would use readings from a station on the ceiling fan production line.

**Does 94 percent mean a breakdown will happen soon?** It means this reading strongly resembles the failure conditions learned from AI4I. To estimate how early we can warn staff, we need timestamped company data and an agreed time window.

[Verified test results](../reports/metrics.json) · [Demo readings and CSV](demo-and-pilot.md#single-reading-walkthrough)
