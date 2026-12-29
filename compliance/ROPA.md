# Record of processing activities (planned deployment)

| Field | Entry |
|---|---|
| Controller | Electricity utility (fictional) that runs the forecasting service |
| Purpose | Next-day load forecasting for fixed groups of at least 10 homes |
| Lawful basis | Consent after notice: PDPA ss. 6 and 7, GDPR Art. 6(1)(a) |
| Data subjects | Account holders and members of their households |
| Data | Half-hourly kWh, meter ID (pseudonymised in the home), region |
| Location | Readings only in each home's encrypted store. Coordinator: masked sums, model, audit log, budget summary |
| Recipients | Utility: group forecasts only |
| Transfers abroad | None planned (PDPA s. 129 would apply) |
| Retention | Readings 13 months. Ledger and audit log while the model is in use |
| Security | SQLCipher (AES-256), keyed HMAC, household-level differential privacy, secure aggregation |
