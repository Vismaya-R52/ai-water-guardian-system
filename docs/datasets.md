\# Datasets



All data listed here is SYNTHETIC (simulated). It is not real-world validation.



\## synthetic\_v2\_multischool.csv

\- 324,000 rows, 1-minute steps, 45 days, 5 schools (A to E)

\- Generator: ml/generate\_data\_v2.py

\- Used by: ml/compare\_v2.py (usage, leak and pump faults)

\- Columns: tank level, pump state, inflow, outflow, anomaly labels

\- Anomalies: night leak, continuous flow, lunch overuse, class burst, tank leak, pump fault, overflow



\## synthetic\_water\_v2.csv

\- 302,400 rows, 1-minute steps, 42 days, 5 schools

\- Generator: not yet in this repository

\- Used by: ml/compare\_wq.py (water quality)

\- Columns: flow, tank level, pH, turbidity, TDS, temperature, anomaly labels

\- Water-quality anomalies: pH shift, turbidity spike, TDS jump



\## Basis

\- From our school survey: tank capacities (3,000 to 30,000 L), lunch-time peak use, overflow from late pump switch-off, insufficient supply at one school

\- Assumed: timetables not reported, pump rates, noise, anomaly events, all water-quality values

