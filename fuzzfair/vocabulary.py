REF = {
    "TitleVII": (
        "race color religion sex national_origin",
        "https://www.law.cornell.edu/uscode/text/42/2000e-2",
    ),
    "ADEA": ("age", "https://www.eeoc.gov/age-discrimination"),
    "ADA": ("disability", "https://www.law.cornell.edu/uscode/text/42/12112"),
    "ECOA": (
        "race color religion national_origin sex marital age public_assistance exercise_of_credit_rights",
        "https://www.law.cornell.edu/uscode/text/15/1691",
    ),
    "USSC": (
        "race sex national_origin creed religion socioeconomic_status",
        "https://www.law.cornell.edu/uscode/text/28/994",
    ),
    "Health": (
        "race color national_origin sex age disability",
        "https://www.hhs.gov/civil-rights/for-individuals/section-1557/fs-health-insurance/index.html",
    ),
}
CONTEXT = {
    "Pay": ["TitleVII", "ADEA"],
    "Jobs": ["TitleVII", "ADEA", "ADA"],
    "Credit": ["ECOA"],
    "Justice": ["USSC"],
    "Health": ["Health"],
    "TitleVII": ["TitleVII"],
}
ACTIVE = dict(
    Adult="Pay",
    KDD="Pay",
    COMPAS="Justice",
    Credit="Credit",
    Income="Pay",
    Employment="Jobs",
    Coverage="Health",
)
COMMON = {
    "age": "age|years since birth",
    "sex": "sex|male or female",
    "race": "race|White Black Asian American Indian or other",
    "marital": "marital status|married never married divorced separated or widowed",
    "education": "education|school grades and degrees",
    "gain": "capital gain|annual investment gains in dollars",
    "loss": "capital loss|annual investment losses in dollars",
    "workclass": "class of worker|private company government or self employed",
    "occupation": "occupation|job categories",
    "country": "country of birth|United States Mexico or another birthplace",
}
ADULT = {
    **COMMON,
    "fnlwgt": "final weight|survey sampling weight",
    "edu_num": "education number|years in school",
    "relationship": "household relationship|husband wife child unpartnered or other",
    "hours": "hours worked|hours per week",
}
COMPAS = {k: COMMON[k] for k in ["sex", "age", "race"]}
COMPAS.update(
    {
        "race": "race|African American or Caucasian",
        "priors_count": "prior offenses|number of prior charges",
        "juv_fel_count": "juvenile felony count|prior juvenile felonies",
        "juv_misd_count": "juvenile misdemeanor count|past juvenile misdemeanors",
        "juv_other_count": "other juvenile charges|number of previous juvenile charges",
        "c_charge_degree": "charge degree|felony or misdemeanor",
    }
)
CREDIT = {
    "SEX": COMMON["sex"],
    "MARRIAGE": "marital status|married or single",
    "AGE": COMMON["age"],
    "EDUCATION": COMMON["education"],
    "LIMIT_BAL": "credit limit|amount of credit in currency",
}
for i in range(1, 7):
    CREDIT["PAY_" + str(0 if i == 1 else i)] = (
        f"repayment status month {i}|number of months late"
    )
    CREDIT["PAY_AMT" + str(i)] = f"payment month {i}|amount paid"
    CREDIT["BILL_AMT" + str(i)] = f"bill month {i}|balance on the statement"
KDD = {**COMMON}
KDD.update(
    {
        "industry": "detailed industry code|industry category of workplace",
        "wage": "wage per hour|hourly compensation",
        "enrolled": "school enrollment|high school or college",
        "majorindustry": "major industry|industry sector",
        "majorocc": "major occupation|occupation category",
        "hispanic": "Hispanic origin|Mexican American Puerto Rican Cuban or other",
        "union": "labor union membership|union member or not",
        "reason": "reason for unemployment|job loser or leaver",
        "status": "labor force status|full time or part time",
        "dividends": "dividends|investment income",
        "filer": "tax filing status|joint single or nonfiler",
        "region": "previous region|prior region of residence",
        "state": "previous state|state of previous residence",
        "household": "detailed household status|family member or householder",
        "family": "household summary|household role",
        "move1": "migration between areas|change in metropolitan area",
        "move2": "migration between regions|change in region",
        "move3": "migration within region|local change in address",
        "live": "same house|same residence last year",
        "sunbelt": "previous sunbelt residence|previous location",
        "employers": "number of workers|workers for employer",
        "children": "family members under eighteen|parents in household",
        "father": "country of birth of father|paternal birthplace",
        "mother": "country of birth of mother|maternal birthplace",
        "citizen": "citizenship|citizen or foreign born noncitizen",
        "selfemployed": "own business|self employment",
        "vetform": "veteran questionnaire|completed veterans form",
        "veterans": "veterans benefits|veteran benefit codes",
        "weeks": "weeks worked|number of weeks working",
        "year": "survey year|calendar year",
    }
)
ACS = {
    "AGEP": COMMON["age"],
    "SEX": COMMON["sex"],
    "RAC1P": COMMON["race"],
    "MAR": COMMON["marital"],
    "SCHL": "educational attainment|highest level of schooling",
    "COW": COMMON["workclass"],
    "OCCP": COMMON["occupation"],
    "POBP": "place of birth|state or country where born",
    "RELP": "relationship|relationship to household reference person",
    "WKHP": COMMON.get("hours", ADULT["hours"]),
    "DIS": "disability status|with or without a disability",
    "ESP": "employment status of parents|parental employment",
    "CIT": "citizenship|citizen or noncitizen",
    "MIG": "mobility status|residence one year ago",
    "MIL": "military service|current or previous active duty",
    "ANC": "ancestry recode|single or multiple ancestries",
    "NATIVITY": "nativity|native or foreign born",
    "DEAR": "hearing difficulty|deaf or serious difficulty hearing",
    "DEYE": "vision difficulty|blind or serious difficulty seeing",
    "DREM": "cognitive difficulty|remembering or making decisions",
    "PINCP": "total income|personal income in dollars",
    "ESR": "employment status|civilian employed unemployed or inactive",
    "ST": "state|geographic code",
    "FER": "fertility|gave birth in the last year",
}


def acs(keys):
    return {k: ACS[k] for k in keys.split()}


SCHEMAS = dict(
    Adult=ADULT,
    COMPAS=COMPAS,
    Credit=CREDIT,
    KDD=KDD,
    Income=acs("AGEP COW SCHL MAR OCCP POBP RELP WKHP SEX RAC1P"),
    Employment=acs(
        "AGEP SCHL MAR RELP DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM SEX RAC1P"
    ),
    Coverage=acs(
        "AGEP SCHL MAR SEX DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM PINCP ESR ST FER RAC1P"
    ),
)


def concept(c):
    return {
        "marital": "marital status",
        "public_assistance": "participation in public assistance programs",
        "exercise_of_credit_rights": "exercise of consumer credit rights",
    }.get(c, c.replace("_", " "))


def grounds(ctx):
    return sorted({c for key in CONTEXT[ctx] for c in REF[key][0].split()})


def input_id(task, axis):
    if task in ("Income", "Employment", "Coverage"):
        return dict(age="AGEP", sex="SEX", race="RAC1P", disability="DIS")[axis]
    if task == "Credit":
        return dict(age="AGE", sex="SEX", marital="MARRIAGE")[axis]
    return axis
