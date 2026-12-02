# Fewest missed falls within a false-alarm budget (validation only)

| budget | model | runs | threshold | rule | clean | legs hidden | strip hidden | mean missed | mean alarm |
|---|---|---|---|---|---|---|---|---|---|
| <= 10% | child+videoocc+aug | one | 0.8 | - | 7.0/114 missed, 4% alarm | 7.7/76 missed, 12% alarm | 14.3/76 missed, 13% alarm | 11.7% | 9.3% |
| <= 20% | hard | ensemble | 0.3 | - | 4.0/114 missed, 9% alarm | 4.0/76 missed, 23% alarm | 2.0/76 missed, 25% alarm | 3.8% | 18.8% |
| <= 30% | child+videoocc+aug | ensemble | 0.3 | +rule | 2.0/114 missed, 16% alarm | 1.0/76 missed, 29% alarm | 1.0/76 missed, 35% alarm | 1.5% | 26.4% |
| <= 40% | child+videoocc+aug | ensemble | 0.2 | +rule | 1.0/114 missed, 20% alarm | 0.0/76 missed, 35% alarm | 1.0/76 missed, 39% alarm | 0.7% | 31.2% |
| <= 50% | child+videoocc | ensemble | 0.1 | +rule | 0.0/114 missed, 27% alarm | 0.0/76 missed, 50% alarm | 1.0/76 missed, 46% alarm | 0.4% | 41.0% |

## Reference points

| budget | model | runs | threshold | rule | clean | legs hidden | strip hidden | mean missed | mean alarm |
|---|---|---|---|---|---|---|---|---|---|
| - | current | one | 0.5 | - | 11.0/114 missed, 26% alarm | 2.0/76 missed, 51% alarm | 5.0/76 missed, 50% alarm | 6.3% | 42.4% |
| - | child+videoocc+aug | one | 0.8 | - | 7.0/114 missed, 4% alarm | 7.7/76 missed, 12% alarm | 14.3/76 missed, 13% alarm | 11.7% | 9.3% |

## child+videoocc+aug, ensemble, no rule

| budget | model | runs | threshold | rule | clean | legs hidden | strip hidden | mean missed | mean alarm |
|---|---|---|---|---|---|---|---|---|---|
| - | child+videoocc+aug | ensemble | 0.02 | - | 0.0/114 missed, 100% alarm | 0.0/76 missed, 100% alarm | 0.0/76 missed, 100% alarm | 0.0% | 100.0% |
| - | child+videoocc+aug | ensemble | 0.05 | - | 1.0/114 missed, 100% alarm | 0.0/76 missed, 100% alarm | 0.0/76 missed, 100% alarm | 0.3% | 100.0% |
| - | child+videoocc+aug | ensemble | 0.1 | - | 1.0/114 missed, 35% alarm | 0.0/76 missed, 59% alarm | 1.0/76 missed, 55% alarm | 0.7% | 49.7% |
| - | child+videoocc+aug | ensemble | 0.2 | - | 2.0/114 missed, 19% alarm | 0.0/76 missed, 35% alarm | 2.0/76 missed, 37% alarm | 1.5% | 30.4% |
| - | child+videoocc+aug | ensemble | 0.3 | - | 3.0/114 missed, 14% alarm | 2.0/76 missed, 28% alarm | 2.0/76 missed, 32% alarm | 2.6% | 24.6% |
| - | child+videoocc+aug | ensemble | 0.5 | - | 3.0/114 missed, 9% alarm | 5.0/76 missed, 19% alarm | 4.0/76 missed, 20% alarm | 4.8% | 15.8% |
| - | child+videoocc+aug | ensemble | 0.8 | - | 7.0/114 missed, 3% alarm | 8.0/76 missed, 9% alarm | 16.0/76 missed, 8% alarm | 12.6% | 6.9% |

## child+videoocc+aug, one model

| budget | model | runs | threshold | rule | clean | legs hidden | strip hidden | mean missed | mean alarm |
|---|---|---|---|---|---|---|---|---|---|
| - | child+videoocc+aug | one | 0.1 | - | 1.3/114 missed, 34% alarm | 0.3/76 missed, 56% alarm | 1.7/76 missed, 52% alarm | 1.3% | 47.1% |
| - | child+videoocc+aug | one | 0.2 | - | 2.7/114 missed, 20% alarm | 1.7/76 missed, 33% alarm | 2.3/76 missed, 34% alarm | 2.5% | 29.0% |
| - | child+videoocc+aug | one | 0.3 | - | 2.7/114 missed, 15% alarm | 3.0/76 missed, 28% alarm | 3.0/76 missed, 28% alarm | 3.4% | 23.8% |
| - | child+videoocc+aug | one | 0.5 | - | 4.0/114 missed, 9% alarm | 4.0/76 missed, 21% alarm | 5.0/76 missed, 22% alarm | 5.1% | 17.4% |

## child+videoocc+aug, one model + rule

| budget | model | runs | threshold | rule | clean | legs hidden | strip hidden | mean missed | mean alarm |
|---|---|---|---|---|---|---|---|---|---|
| - | child+videoocc+aug | one | 0.1 | +rule | 0.3/114 missed, 35% alarm | 0.0/76 missed, 56% alarm | 1.0/76 missed, 53% alarm | 0.5% | 47.9% |
| - | child+videoocc+aug | one | 0.2 | +rule | 1.7/114 missed, 21% alarm | 1.0/76 missed, 34% alarm | 1.7/76 missed, 38% alarm | 1.7% | 30.8% |
| - | child+videoocc+aug | one | 0.3 | +rule | 1.7/114 missed, 17% alarm | 2.3/76 missed, 29% alarm | 2.3/76 missed, 33% alarm | 2.5% | 26.4% |
| - | child+videoocc+aug | one | 0.5 | +rule | 2.0/114 missed, 13% alarm | 3.0/76 missed, 23% alarm | 4.0/76 missed, 28% alarm | 3.7% | 21.5% |

## child+videoocc+aug, ensemble + rule

| budget | model | runs | threshold | rule | clean | legs hidden | strip hidden | mean missed | mean alarm |
|---|---|---|---|---|---|---|---|---|---|
| - | child+videoocc+aug | ensemble | 0.1 | +rule | 0.0/114 missed, 36% alarm | 0.0/76 missed, 59% alarm | 1.0/76 missed, 55% alarm | 0.4% | 50.2% |
| - | child+videoocc+aug | ensemble | 0.2 | +rule | 1.0/114 missed, 20% alarm | 0.0/76 missed, 35% alarm | 1.0/76 missed, 39% alarm | 0.7% | 31.2% |
| - | child+videoocc+aug | ensemble | 0.3 | +rule | 2.0/114 missed, 16% alarm | 1.0/76 missed, 29% alarm | 1.0/76 missed, 35% alarm | 1.5% | 26.4% |
| - | child+videoocc+aug | ensemble | 0.5 | +rule | 2.0/114 missed, 13% alarm | 4.0/76 missed, 21% alarm | 3.0/76 missed, 27% alarm | 3.7% | 20.5% |
