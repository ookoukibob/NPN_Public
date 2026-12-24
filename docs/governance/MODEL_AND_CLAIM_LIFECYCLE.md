# Model and claim lifecycle (public summary)

This public summary records the claim-boundary rules referenced by code comments.
The full internal lifecycle specification is maintained with the project review
records; this file is included so public source references resolve.

- A Candidate dataset is `CANDIDATE_NOT_QUALIFIED_FOR_TRAINING`; no training
  qualification is implied by candidate generation.
- A model scope is qualified only after the recorded evaluation and validity
  gates; absence of a record is `UNKNOWN`, never qualified.
- Withheld/withdrawn claims remain withheld until a named review changes them.
- Claim scope, validity state, and model output are separate fields; a model
  score never upgrades a Provenance or Validity state.
- See [Data semantics and qualification](DATA_SEMANTICS_AND_QUALIFICATION.md)
  for the candidate-data contract.
