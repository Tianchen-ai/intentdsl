"""Describe the actual published program and its selected parameter row on request."""


def selection(call, winner, trials_us):
    artifact = call.artifact
    identity = {}
    if artifact.receipt is not None:
        header = artifact.receipt
        identity["structures"] = {d["family"]: d["structure"] for d in header["decisions"]}
        identity["row_id"] = winner
        identity["row_selection"] = "forced" if getattr(call, "_forced", False) else "automatic"
        for row in artifact.data.get("rows", ()):
            if row.get("id") == winner and row.get("native"):
                identity["native"] = dict(row["native"])
                break
    return {
        "runtime_identity": identity,
        "winner_row_id": winner,
        "artifact_format": "emitted-program-json",
        "trials_us": [{"row_id": i, "samples": list(samples)}
                      for i, samples in trials_us.items()],
    }
