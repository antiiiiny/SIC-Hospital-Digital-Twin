# Inter-Hospital ICU Transfer Trigger Protocol

## Purpose
This protocol defines when Hospital A should divert ICU-bound ambulances to Hospital B (or C) to reduce bed shortage risk, ED delays, and avoidable deterioration.

## Scope
- Applies to all ICU-level ambulance arrivals across the 3-hospital chain.
- Trigger window uses a 6-hour predictive horizon.
- Supports urban, suburban, and rural hospital sites.

## Trigger Criteria
Initiate diversion when **all** criteria are met:
1. Current ICU occupancy at sending hospital > 85%.
2. Predicted ICU surge probability in 6 hours exceeds the calibrated alert condition.
3. Stabilized alert logic is true (2 consecutive prediction points above threshold).

Operational notes:
- Probability threshold is model-calibrated and reviewed monthly.
- Stabilized alert prevents one-point spikes from triggering diversions.

## Diversion Decision Flow
1. Read current ICU occupancy, overflow queue, and stabilized surge flag.
2. If trigger criteria are true, check candidate receiving hospitals in order:
   - lowest projected ICU occupancy at t+6h,
   - shortest transfer time,
   - no active critical infrastructure alert.
3. Select destination and notify EMS dispatch, ED charge nurse, ICU charge nurse, and bed manager.
4. Reassess every 30 minutes while diversion remains active.

## Diversion Stop Conditions
Stop diversion when any of the following occur for two consecutive checks:
1. ICU occupancy <= 82%.
2. Stabilized surge alert is no longer active.
3. Receiving hospitals can no longer safely accept ICU inflow.

## Safety and Escalation
- If all sites exceed safe ICU thresholds, escalate to regional command and activate contingency surge capacity.
- If transport delay is clinically unsafe, bypass diversion and route to nearest site with immediate critical care support.

## Documentation Requirements
For each trigger episode, record:
- start and stop timestamps,
- occupancy and probability values at trigger time,
- destination hospital selection rationale,
- number of diverted ambulances,
- median ED wait impact,
- wait >12h proxy count.

## KPIs for Monthly Review
1. Diversions per 30-day period (with vs without protocol).
2. Median ED wait time for ICU admissions.
3. Mortality proxy count (wait >12h).
4. False diversion rate (diversion started but no shortage realized).
5. Lead-hit rate of surge alerts by hospital.
