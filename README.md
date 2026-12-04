# CS329H preference elicitation and steering

This repository contains the original CS329H preference-elicitation experiments, the course report's analysis replay, and a later human-oversight pilot.

- [Course report reproduction](course-reproduction/README.md) regenerates both report tables, the response-coverage figure, and the revision diagnostics from the analysis-ready data in this repository. It runs on CPU.
- [Human-oversight follow-up](followups/oversight/README.md) contains the synthetic scenario bank, runner, calibration gates, and analysis. The Llama calibration evaluated an oversight-specific activation direction and a system instruction targeting the same trait.
- The original experimental code is in [scripts](scripts/) and [src](src/). The [replication preregistration](docs/REPLICATION_PREREG.md) and [readout diagnostic protocol](docs/READOUT_DIAGNOSTIC_PREREG.md) document the earlier designs. Some historical inference and reporting commands expect separately prepared model, bank, and run inputs. Use the course replay for a self-contained reproduction of the final course report.
