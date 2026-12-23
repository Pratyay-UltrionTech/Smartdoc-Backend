"""Insurance policy fields extracted by Document Intelligence."""

EXTRACTABLE_FIELDS: list[dict[str, str]] = [
    {
        "key": "policyholder_name",
        "label": "Policyholder Name",
        "placeholder": "Enter policyholder name",
        "description": "Full name of the policyholder / insured person (not the insurance company)",
        "input": "text",
    },
    {
        "key": "date_of_issue",
        "label": "Date of Issue",
        "placeholder": "dd-mm-yyyy",
        "description": "Policy issue / commencement / start date. Prefer dd-mm-yyyy format",
        "input": "date",
    },
    {
        "key": "expiration_date",
        "label": "Expiration Date",
        "placeholder": "dd-mm-yyyy",
        "description": "Policy end / maturity / expiry date. Prefer dd-mm-yyyy format",
        "input": "date",
    },
    {
        "key": "provider_name",
        "label": "Provider Name",
        "placeholder": "Enter provider name",
        "description": "Insurance provider / company name issuing the policy",
        "input": "text",
    },
    {
        "key": "policyholder_address",
        "label": "Policyholder Address",
        "placeholder": "Enter policyholder address",
        "description": "Full postal address of the policyholder",
        "input": "textarea",
    },
    {
        "key": "policy_number",
        "label": "Policy Number",
        "placeholder": "Enter policy number",
        "description": "Unique policy number / policy ID printed on the bond",
        "input": "text",
    },
    {
        "key": "premium_amount",
        "label": "Premium Amount",
        "placeholder": "Enter premium amount",
        "description": "Premium amount with currency if available (instalment or total)",
        "input": "text",
    },
    {
        "key": "deductibles_premiums",
        "label": "Deductibles & Premiums",
        "placeholder": "Enter deductibles & premiums",
        "description": "Deductibles, premium payment frequency, premium paying term, and related premium details",
        "input": "text",
    },
    {
        "key": "terms_exclusions",
        "label": "Terms & Exclusions",
        "placeholder": "Enter terms & exclusions",
        "description": "Key terms, conditions, free-look, exclusions, or limitations summarized from the policy",
        "input": "textarea",
    },
]

FIELD_KEYS = [f["key"] for f in EXTRACTABLE_FIELDS]
