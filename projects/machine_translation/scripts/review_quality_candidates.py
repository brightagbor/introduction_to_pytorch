
from pathlib import Path

import pandas as pd


INPUT_FILE = Path("reports/data_quality/review_candidates.csv")

OUTPUT_FILE = Path(
    "reports/data_quality/review_candidates_reviewed.csv"
)


def save_progress(df: pd.DataFrame) -> None:
    """Save review decisions safely without modifying the original CSV."""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    df.to_csv(temp_file, index=False)
    temp_file.replace(OUTPUT_FILE)


def display_candidate(row: pd.Series, number: int, total: int) -> None:
    """Display one bilingual candidate."""

    print("\n" + "=" * 90)
    print(f"Candidate {number} of {total}")
    print("=" * 90)

    print(f"Split:          {row['split']}")
    print(f"Original line:  {row['line_number']}")
    print(f"Source tokens:  {row['source_tokens']}")
    print(f"Target tokens:  {row['target_tokens']}")
    print(f"Length ratio:   {row['symmetric_ratio']}")

    print("\nENGLISH SOURCE:")
    print("-" * 90)
    print(row["source"])

    print("\nFRENCH TARGET:")
    print("-" * 90)
    print(row["target"])

    print("\n" + "-" * 90)


def main() -> None:

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    # Resume from the reviewed file if it already exists.

    # if OUTPUT_FILE.exists():
    #     df = pd.read_csv(OUTPUT_FILE)
    #     print(f"Resuming from: {OUTPUT_FILE}")
    # else:
    #     df = pd.read_csv(INPUT_FILE)
    #     print(f"Starting from: {INPUT_FILE}")

    if OUTPUT_FILE.exists():
        df = pd.read_csv(
            OUTPUT_FILE,
            dtype={
                "review_status": "string",
                "review_decision": "string",
                "review_notes": "string",
            },
        )
        print(f"Resuming from: {OUTPUT_FILE}")
    else:
        df = pd.read_csv(
            INPUT_FILE,
            dtype={
                "review_status": "string",
                "review_decision": "string",
                "review_notes": "string",
            },
        )
        print(f"Starting from: {INPUT_FILE}")

    # Ensure review columns support text values.
    for column in ["review_status", "review_decision", "review_notes"]:
        df[column] = df[column].astype("string")

    required_columns = {
        "split",
        "line_number",
        "source_tokens",
        "target_tokens",
        "symmetric_ratio",
        "source",
        "target",
        "review_status",
        "review_decision",
        "review_notes",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Only training candidates are eligible for manual training review.
    train_mask = df["split"].eq("train")

    pending_mask = (
        train_mask
        & df["review_status"].fillna("PENDING").eq("PENDING")
    )

    pending_indices = (
        df.loc[pending_mask]
        .sort_values(
            ["symmetric_ratio", "line_number"],
            ascending=[False, True],
        )
        .index.tolist()
    )

    total = len(pending_indices)

    print("\nTRAINING CORPUS REVIEW")
    print(f"Pending candidates: {total:,}")
    print(f"Output file: {OUTPUT_FILE}")

    if total == 0:
        print("\nNo pending training candidates remain.")
        print("\nCurrent training review summary:")
        print(df.loc[train_mask, "review_status"].value_counts())
        return

    print(
        """
DECISIONS

  a = ACCEPT   English and French are genuinely aligned.
  r = REJECT   Pair is misaligned, corrupted, or unusable.
  s = SKIP     Leave this pair pending and continue.
  q = QUIT     Save progress and exit.

"""
    )

    for position, index in enumerate(pending_indices, start=1):

        row = df.loc[index]

        display_candidate(row, position, total)

        while True:

            decision = input(
                "[a]ccept / [r]eject / [s]kip / [q]uit: "
            ).strip().lower()

            if decision in {"a", "r", "s", "q"}:
                break

            print("Invalid choice. Enter a, r, s, or q.")

        if decision == "q":
            save_progress(df)
            print("\nProgress saved. You can resume later.")
            return

        if decision == "s":
            print("Skipped. Candidate remains pending.")
            continue

        if decision == "a":

            # note = input(
            #     "Optional acceptance note (Enter to skip): "
            # ).strip()

            note = input(
                "Optional note explaining why this pair is correctly aligned: "
            ).strip()
            
            df.at[index, "review_status"] = "ACCEPTED"
            df.at[index, "review_decision"] = "ACCEPT"

        else:

            note = input(
                "Reason for rejection: "
            ).strip()

            df.at[index, "review_status"] = "REJECTED"
            df.at[index, "review_decision"] = "REJECT"

        df.at[index, "review_notes"] = note

        # Save after every decision so progress is not lost.
        save_progress(df)

        print("Decision saved.")

    print("\n" + "=" * 90)
    print("REVIEW SESSION COMPLETED")
    print("=" * 90)

    train = df.loc[train_mask]

    print("\nTraining review summary:")
    print(train["review_status"].value_counts(dropna=False))

    print(f"\nReviewed file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
