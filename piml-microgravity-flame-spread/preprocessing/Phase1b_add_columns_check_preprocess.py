# -*- coding: utf-8 -*-
"""
Phase 1b - Add the professor's columns, check the equation terms, preprocess
PIML for FSR under confinement - Sherri Son - Nov 2026

WHAT THIS SCRIPT DOES
  Step 1  Load the database: ALL rows, ALL 46 columns, original column names.
  Step 2  Add the columns agreed with the professor (Nov 9 meeting):
            r      fuel-to-oxygen mass ratio      (Eq. 1)  from the fuel's chemical formula
            D      wall-to-wall distance          (Eq. 1)  from 'Internal Dimensions '
            H      fuel-to-wall distance          (Eq. 2)  D / 2, fuel assumed centred
            T_f    flame temperature              (Eq. 2)  average of the 18 measured values
            T_amb  ambient temperature            (Eq. 2)  300 K
            U_c    airflow speed in the gap       (Eq. 1)  |Flow Velocity|
  Step 3  Check that every term of both equations now exists in the database.
  Step 4  Preprocessing: turn text into numbers where the column is numeric, clean text columns,
          then fill missing inputs with reasoned rules (4f) and re-check what is still missing (4g).
  Step 5  Save.
  No column is renamed, dropped or selected. New columns are added at the end.

HOW TO RUN IN SPYDER
  - Each block starting with "# %%" is a cell. Click inside it and press Shift+Enter
    (runs the cell and moves to the next). Run them in order. F5 runs everything.
  - Output prints in the IPython Console. Tables (e.g. df, term_check) also appear in the
    Variable Explorer: double-click to open them like a spreadsheet.
  - At the bottom of each cell is an EXPECTED OUTPUT comment. If the console differs, stop.
"""

# %% Step 1 - Load the database (every row, every column, names unchanged)
# CSV line 1 holds category labels (Sample, Flow, ...); line 2 holds the column names -> header=1.
# Everything is read as TEXT first (dtype=str). Step 4 converts numbers, so we can see exactly what
# could not be converted.

import re
from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)

# ---- WHERE IS THE CSV? -------------------------------------------------
# Put the CSV in the SAME folder as this .py file and type its exact name below.
try:
    FOLDER = Path(__file__).resolve().parent      # folder this script is saved in
except NameError:                                 # if code is pasted into the console
    FOLDER = Path.cwd()
FILE = FOLDER / "Microgravity_Database_Rivera_2026_dimensions_corrected_v2.xlsx - Sheet1 (1) (1).csv"

if not FILE.exists():
    print("CSV not found at:", FILE)
    print("CSV files in", FOLDER, ":", [p.name for p in FOLDER.glob("*.csv")])
    raise FileNotFoundError("Fix the FILE name above to match one of the names printed, then run again.")
# -----------------------------------------------------------------------

df = pd.read_csv(FILE, header=1, dtype=str)
n_original_columns = df.shape[1]
print(df.shape)
print(list(df.columns))

# ---- EXPECTED OUTPUT ----
# (5087, 46), then the 46 column names exactly as in the CSV.
# Two names to know:
#   'Internal Dimensions '  has a trailing space in the CSV, so the code below uses it with the space.
#   'Unnamed: 45'           is the last column, which has no header in the CSV. It holds extra notes
#                           (Orientation, T_init, maximum flame temperature, ...). Pandas names it this.


# %% Step 2a - r: fuel-to-oxygen mass ratio  ->  new column 'r_fuel_O2_mass_ratio'
# r = kg of fuel burned per kg of O2 for complete burning (Li et al. 2021, Sec. 3.3).
# A fuel CxHyOzNw burns as:  CxHyOzNw + (x + y/4 - z/2) O2 -> x CO2 + y/2 H2O + w/2 N2
# so  r = molar mass of fuel / (32.00 * (x + y/4 - z/2)).
# Hand check, cellulose C6H10O5: O2 = 6 + 2.5 - 2.5 = 6;  M = 162.14;  r = 162.14 / 192 = 0.845.
#
# The database has no chemical-formula column, only 'Material of sample' names, so MATERIAL_TO_FUEL
# below is the assumption: each line says which formula a material name gets. Change any line you
# disagree with. Materials not listed (metal-core wires, fluoropolymers like ETFE/Teflon, silicones,
# Nomex/Kevlar) get no r, because the C-H-O formula does not describe them.
#
# SIBAL is 75% cotton / 25% fibreglass (NASA Saffire report, Ferkul et al. 2017). Only cotton burns,
# but rho_s * tau in Li's equation counts the whole fabric, so r(SIBAL) = r(cellulose) / 0.75 = 1.126.

ATOMIC_WEIGHT = {"C": 12.011, "H": 1.008, "O": 15.999, "N": 14.007}   # g/mol

def calc_r(formula):
    """'C6H10O5' -> r. Molar mass is added up from atomic weights; nothing typed by hand."""
    atoms = {el: float(n) if n else 1.0 for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", formula)}
    molar_mass = sum(ATOMIC_WEIGHT[el] * n for el, n in atoms.items())
    o2_needed = atoms.get("C", 0) + atoms.get("H", 0) / 4 - atoms.get("O", 0) / 2
    return molar_mass / (2 * ATOMIC_WEIGHT["O"] * o2_needed)

FUEL_FORMULA = {                        # fuel -> repeat-unit formula   (confidence)
    "cellulose":         "C6H10O5",      # high: paper, cotton, tissue, Kimwipes
    "PMMA":              "C5H8O2",       # high
    "cellulose acetate": "C10H14O7",     # medium: diacetate assumed (triacetate gives 0.751)
    "polyethylene":      "C2H4",         # high
    "polypropylene":     "C3H6",         # high
    "polystyrene":       "C8H8",         # high
    "PET":               "C10H8O4",      # high
    "polycarbonate":     "C16H14O3",     # high
    "polyoxymethylene":  "CH2O",         # high
    "nylon 6":           "C6H11NO",      # high
    "polyimide":         "C22H10N2O5",   # high (Kapton)
    "phenolic":          "C7H6O",        # LOW: approximate, foam formula not given in papers
    "polyurethane":      "CH1.8O0.3N0.05",  # LOW: generic foam formula, varies by product
}
r_table = pd.DataFrame({"formula": FUEL_FORMULA,
                        "r": {k: round(calc_r(v), 4) for k, v in FUEL_FORMULA.items()}})
print(r_table)

# material name (lower case, spaces trimmed) -> (fuel, burnable fraction of the sample)
MATERIAL_TO_FUEL = {}
for name in ["kimwipes", "whatman 44 filter paper", "cellulosic tspacecraftue", "cellulosic paper",
             "cellulosic fuel", "cellulosic strand", "filter paper", "tengu paper",
             "white bond paper type 115; 25% rag",
             "silkspan type 00; manila hemp and cellulosic fibers", "cotton"]:
    MATERIAL_TO_FUEL[name] = ("cellulose", 1.0)
MATERIAL_TO_FUEL["sibal"] = ("cellulose", 0.75)                    # 75% cotton (NASA 2017)
for name in ["pmma", "cast pmma", "clear cast pmma", "extruded pmma", "polymethyl methacrylate",
             "organic glass co-120"]:
    MATERIAL_TO_FUEL[name] = ("PMMA", 1.0)
MATERIAL_TO_FUEL["cellulose acetate sheet; mil spec lp-504"] = ("cellulose acetate", 1.0)
for fuel, names in {"polyethylene": ["ldpe", "hdpe", "polyethylene"],
                    "polypropylene": ["pp", "polypropylene"],
                    "polystyrene": ["ps", "polystyrene", "high-impact polystyrene"],
                    "PET": ["polyethylene-terephthalate", "polyethyleneterephthalate band", "pet lavsan", "mylar g"],
                    "polycarbonate": ["polycarbonate", "polycarbonate pk-lt-10", "polycarbonate pc-lt-10"],
                    "polyoxymethylene": ["polyoxymethylene (delrin)"],
                    "nylon 6": ["polycaprolactam", "capron fabric"],
                    "polyimide": ["kapton"],
                    "phenolic": ["polyphenolic open-cell foam"],
                    "polyurethane": ["polyurethane foam fuel", "polyurethane"]}.items():
    for name in names:
        MATERIAL_TO_FUEL[name] = (fuel, 1.0)

def r_for_material(material):
    key = str(material).strip().lower()
    if key.startswith("bleached cheesecloth"):            # 3 cheesecloth variants
        key_fuel = ("cellulose", 1.0)
    else:
        key_fuel = MATERIAL_TO_FUEL.get(key)
    if key_fuel is None:
        return np.nan                                     # material not mapped -> no r
    fuel, burnable_fraction = key_fuel
    return calc_r(FUEL_FORMULA[fuel]) / burnable_fraction

df["r_fuel_O2_mass_ratio"] = df["Material of sample"].map(r_for_material)

print("\nrows with r:", df["r_fuel_O2_mass_ratio"].notna().sum(), "of", len(df))
print("materials with no r (top 10 by rows):")
print(df.loc[df["r_fuel_O2_mass_ratio"].isna(), "Material of sample"].value_counts().head(10))

# ---- EXPECTED OUTPUT ----
# r_table: cellulose 0.8445, PMMA 0.5215, cellulose acetate 0.7695, polyethylene 0.2922,
#          phenolic 0.4146, polyurethane 0.4646 (13 fuels in total).
# rows with r: 2568 of 5087.
# Top unmapped materials: "NiCr core; LDPE outer" 553, "Cu core; LDPE outer" 522,
# "Cu core; ETFE outer" 226, ... PDMS (silicone) 158, Nomex - wires and non-C-H-O materials.
# Every flat, microgravity row with a spread rate gets an r (826 of 826).


# %% Step 2b - D: wall-to-wall distance  ->  new column 'D_wall_to_wall_m'
# Rule: D = the SMALLEST length written in 'Internal Dimensions ' (for a round chamber, its
# diameter), converted from mm to m. It is the narrowest wall-to-wall distance around the flame.
# For the confinement papers this picks the baffle/plate gap:
#   Li 2021 "75 mm x 30 mm" -> 30 mm;  Sharma 2024 "76mm x 76mm x 20mm" -> 20 mm;
#   Wang 2015 "300 mm x 150 mm x 15 mm" -> 15 mm.
# Entries given only as a volume ("Free volume: 90 L", "1.1 m^3") or empty get no D.

def smallest_length_m(text):
    lengths_mm = [float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*mm", str(text))]
    return min(lengths_mm) / 1000 if lengths_mm else np.nan

df["D_wall_to_wall_m"] = df["Internal Dimensions "].map(smallest_length_m)

print("rows with D:", df["D_wall_to_wall_m"].notna().sum(), "of", len(df))
print(df.groupby("Internal Dimensions ")["D_wall_to_wall_m"].first().mul(1000)
        .rename("D_mm").head(15))

# ---- EXPECTED OUTPUT ----
# rows with D: 4555 of 5087  (532 rows have no dimensions, or only a volume such as "1.1 m³").
# Examples: "120 mm x 120 mm x 290 mm" -> 120 mm;  "1090 mm x 460 mm x 305 mm" -> 305 mm;
#           "1.1 m³" -> NaN.


# %% Step 2c - H: fuel-to-wall distance  ->  new column 'H_fuel_to_wall_m'
# Professor: assume the fuel sits in the middle between the walls (the typical set-up), so H = D / 2.
# Sharma 2024 confirms it for its own data: paper H = 1, 1.5, 2 cm; database D = 20, 30, 40 mm.

df["H_fuel_to_wall_m"] = df["D_wall_to_wall_m"] / 2
print("rows with H:", df["H_fuel_to_wall_m"].notna().sum())

# ---- EXPECTED OUTPUT ----
# rows with H: 4555 (same rows as D).


# %% Step 2d - T_f: flame temperature  ->  new column 'T_f_flame_K'
# 18 rows of 'Unnamed: 45' say "maximum flame temperature = ... K". Professor: use their average as
# one value for every row (the flame temperature is not known per test, but this is in the right range).
# Caveat for the write-up: all 18 come from ONE paper (Fujita et al. 2000), which burned wires.

flame_temps = pd.to_numeric(
    df["Unnamed: 45"].str.extract(r"maximum flame temperature\s*=\s*([\d.]+)\s*K")[0], errors="coerce").dropna()
T_F = round(flame_temps.mean())
df["T_f_flame_K"] = float(T_F)

print("n =", len(flame_temps), "| min =", flame_temps.min(), "| max =", flame_temps.max(),
      "| mean =", round(flame_temps.mean(), 1))
print("T_f used for every row:", T_F, "K")

# ---- EXPECTED OUTPUT ----
# n = 18 | min = 1430.0 | max = 2130.0 | mean = 1926.7
# T_f used for every row: 1927 K   (professor's range 1400-2100 K; midpoint 1750 K - ask which to use)


# %% Step 2e - T_amb: ambient temperature  ->  new column 'T_amb_ambient_K'
# Professor: 300 K (room temperature) for everyone.
# 'Unnamed: 45' gives a starting temperature (T_init) for 18 rows; the paper's own value is used:
#   12 rows say 20 C   -> 293.15 K.
#    6 rows say -118 C -> 155.15 K. CHECKED in the paper (Andracchio & Cochran 1974, NASA TM X-3055,
#                         p. 3-4 and Table I): these tests burned cellulose acetate in SUPERCRITICAL
#                         oxygen at 634 N/cm2 (920 psia, about 63 atm) and -118 C, with the chamber
#                         deliberately cooled by liquid nitrogen. So -118 C is real, not a typo.
#                         (CSV lines 45-50. These conditions are far outside every other row - see the
#                          note in Step 4g.)

df["T_amb_ambient_K"] = 300.0
t_init_C = pd.to_numeric(df["Unnamed: 45"].str.extract(r"T_init\s*=\s*(-?[\d.]+)\s*C")[0], errors="coerce")
df.loc[t_init_C.notna(), "T_amb_ambient_K"] = t_init_C[t_init_C.notna()] + 273.15

print(df["T_amb_ambient_K"].value_counts())

# ---- EXPECTED OUTPUT ----
# 300.00 -> 5069 rows, 293.15 -> 12 rows, 155.15 -> 6 rows.


# %% Step 2f - U_c: airflow speed in the gap  ->  new column 'U_c_gap_flow_m_s'
# First estimate: U_c = |Flow Velocity| (the sign only says the direction; Eq. 1 needs the speed).
# Li 2021 (their Eq. 3) corrects this for the narrowed gap; that refinement is not applied yet.
# NOT filled from Reynolds: for the 981 rows with no Flow Velocity, Re * nu / L gives exactly
# 0.001 m/s every time - a placeholder the database author used, not a measurement.

df["U_c_gap_flow_m_s"] = pd.to_numeric(df["Flow Velocity (m/s)"], errors="coerce").abs()
print("rows with U_c:", df["U_c_gap_flow_m_s"].notna().sum(),
      "| of which 0 (no flow):", df["U_c_gap_flow_m_s"].eq(0).sum())
print("\ncolumns now:", df.shape[1], "(", n_original_columns, "original +", df.shape[1] - n_original_columns, "new )")

# ---- EXPECTED OUTPUT ----
# rows with U_c: 4052 | of which 0 (no flow): 159
# columns now: 52 ( 46 original + 6 new )


# %% Step 3 - Check: does every equation term now exist in the database?
# Eq. 1  Li et al. 2021 (concurrent):   V_f * rho_s * tau = U_c * rho_air * D * Y_O2 * r
# Eq. 2  Delichatsios et al. 2005 (opposed):
#        V_f = [k_g (T_f - T_ign) / (rho_s c_s (T_ign - T_amb) sqrt(alpha_s) alpha_g^(1/4))]^2 * sqrt(U / H)
#
# For each term: which column holds it, does that column exist, and in how many rows is it filled?
#   "existing column"       = already in the original database
#   "new column (Step 2)"   = added above with the professor's assumption
#   "exact conversion"      = not a column, but calculated exactly from existing columns, no assumption:
#                             Y_O2 = 'Oxygen Concentration' x 0.032 / 'gas_M'  (mole -> mass fraction)
#                             tau  = 2 x 'half_thickness'
# "filled" counts non-empty cells over ALL 5087 rows; the last column counts only the flat,
# microgravity rows with a recorded, non-zero airflow (the 542 rows the equations will be tested on).

TERMS = [  # (equation, symbol, meaning, column(s), kind)
    ("Eq1", "V_f",     "flame-spread rate",            ["FSR (m/s)"],                          "existing column"),
    ("Eq1", "U_c",     "airflow speed in the gap",     ["U_c_gap_flow_m_s"],                   "new column (Step 2)"),
    ("Eq1", "rho_air", "gas density",                  ["gas_density_kg_m3"],                  "existing column"),
    ("Eq1", "D",       "wall-to-wall distance",        ["D_wall_to_wall_m"],                   "new column (Step 2)"),
    ("Eq1", "Y_O2",    "O2 mass fraction",             ["Oxygen Concentration", "gas_M"],      "exact conversion"),
    ("Eq1", "r",       "fuel-to-O2 mass ratio",        ["r_fuel_O2_mass_ratio"],               "new column (Step 2)"),
    ("Eq1", "rho_s",   "fuel density",                 ["fuel_density_kg_m3"],                 "existing column"),
    ("Eq1", "tau",     "fuel thickness",               ["half_thickness"],                     "exact conversion"),
    ("Eq2", "V_f",     "flame-spread rate",            ["FSR (m/s)"],                          "existing column"),
    ("Eq2", "k_g",     "gas thermal conductivity",     ["gas_k"],                              "existing column"),
    ("Eq2", "T_f",     "flame temperature",            ["T_f_flame_K"],                        "new column (Step 2)"),
    ("Eq2", "T_ign",   "ignition (pyrolysis) temp.",   ["fuel_pyrolysis_T_K"],                 "existing column"),
    ("Eq2", "rho_s",   "fuel density",                 ["fuel_density_kg_m3"],                 "existing column"),
    ("Eq2", "c_s",     "fuel specific heat",           ["fuel_cp_J_kgK"],                      "existing column"),
    ("Eq2", "T_amb",   "ambient temperature",          ["T_amb_ambient_K"],                    "new column (Step 2)"),
    ("Eq2", "alpha_s", "fuel thermal diffusivity",     ["fuel_alpha_m2_s"],                    "existing column"),
    ("Eq2", "alpha_g", "gas thermal diffusivity",      ["gas_alpha_m2_s"],                     "existing column"),
    ("Eq2", "U",       "opposing airflow speed",       ["U_c_gap_flow_m_s"],                   "new column (Step 2)"),
    ("Eq2", "H",       "fuel-to-wall distance",        ["H_fuel_to_wall_m"],                   "new column (Step 2)"),
]

def filled(columns, rows):
    """number of rows where ALL the given columns have a value (empty text counts as missing)"""
    ok = pd.Series(True, index=df.index)
    for c in columns:
        ok &= df[c].notna() & df[c].astype(str).str.strip().ne("")
    return int((ok & rows).sum())

# the rows the equations will be tested on (used only for counting here; nothing is removed)
flow = pd.to_numeric(df["Flow Velocity (m/s)"], errors="coerce")
test_rows = (df["Geometry of Sample"].str.strip().str.lower().eq("flat")
             & pd.to_numeric(df["Gravity"], errors="coerce").between(0, 0.01)
             & pd.to_numeric(df["FSR (m/s)"], errors="coerce").gt(0)
             & flow.notna() & flow.ne(0))
all_rows = pd.Series(True, index=df.index)

term_check = pd.DataFrame([{
    "equation": eq, "term": sym, "meaning": meaning, "column(s)": " + ".join(cols), "kind": kind,
    "column exists": all(c in df.columns for c in cols),
    "filled, all 5087 rows": filled(cols, all_rows),
    f"filled, {int(test_rows.sum())} test rows": filled(cols, test_rows),
} for eq, sym, meaning, cols, kind in TERMS])
print(term_check)
print("\nevery term has a column:", term_check["column exists"].all())

# ---- EXPECTED OUTPUT ----
# 19 rows; "column exists" is True for all 19 -> every term has a column: True
# In the 542 test rows every term is filled in all 542 rows, EXCEPT D and H: 523 of 542.
# (Over all 5087 rows: FSR 2627, r 2568, U_c 4052, D/H 4555 - the missing ones are mostly rows
#  outside the test set: wires, no-ignition tests, no-flow tests.)
# The 19 rows without D/H are Carney 2021 (8) and Vetturini 2020 (11): 'Internal Dimensions ' is
# empty in the database -> look up the chamber size in those two papers.


# %% Step 4a - Preprocessing: columns that hold only numbers (stored as text) -> numbers
# A column is "numeric" if every filled cell can be read as a number. Those are converted in place
# (same column name). Empty cells become NaN. The check prints any cell that failed.

numeric_columns = []
for c in df.columns:
    filled_cells = df[c].dropna().astype(str).str.strip()
    filled_cells = filled_cells[filled_cells.ne("")]
    if len(filled_cells) and pd.to_numeric(filled_cells, errors="coerce").notna().all():
        numeric_columns.append(c)

for c in numeric_columns:
    df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan}),
                          errors="coerce").astype("float64")

print(len(numeric_columns), "columns converted to numbers:")
print(numeric_columns)

# ---- EXPECTED OUTPUT ----
# 35 columns converted to numbers: 29 database columns (half_thickness ... Flow Velocity (m/s),
# Gravity, Ignition Power (W), Ignition Time (s), HRR) + the 6 new columns.
# 'FSR (m/s)' and 'Flame Length' are NOT in the list: they mix numbers and text -> Step 4b.


# %% Step 4b - Preprocessing: the two mixed columns
# 'FSR (m/s)': 2612 numbers + 15 cells like "Vf0G/Vf1G = 0.92" (ratio of microgravity to normal-
#   gravity spread rate, NOT a speed). Those 15 become NaN. Their original text is saved in
#   removed_text_cells so nothing is lost.
# 'Flame Length': mixes units between papers - "2.4 cm", "78 mm", 0.06 (Meyer, metres), and plain
#   numbers with no unit (most look like mm). Cells written with a unit are converted to mm; plain
#   numbers are left as they are. Flame length is not in either equation, so this only matters if
#   you use it later - flag it for the professor.

removed_text_cells = []

fsr_text = df["FSR (m/s)"].astype(str).str.strip()
fsr_num = pd.to_numeric(fsr_text, errors="coerce")
bad = df["FSR (m/s)"].notna() & fsr_num.isna()
for i in df.index[bad]:
    removed_text_cells.append({"csv_line": i + 3, "column": "FSR (m/s)", "original_text": df.at[i, "FSR (m/s)"]})
df["FSR (m/s)"] = fsr_num.astype("float64")
print("FSR (m/s): text cells set to NaN:", int(bad.sum()))

def flame_length_mm(cell):
    if pd.isna(cell):
        return np.nan
    text = str(cell).strip()
    m = re.fullmatch(r"([\d.]+)\s*(mm|cm|m)", text)
    if m:
        value, unit = float(m.group(1)), m.group(2)
        return value * {"mm": 1, "cm": 10, "m": 1000}[unit]
    return pd.to_numeric(text, errors="coerce")           # plain number: unit unknown, kept as is

had_unit = df["Flame Length"].astype(str).str.contains(r"[a-z]", regex=True) & df["Flame Length"].notna()
df["Flame Length"] = df["Flame Length"].map(flame_length_mm).astype("float64")
print("Flame Length: cells with a written unit converted to mm:", int(had_unit.sum()))

removed_text_cells = pd.DataFrame(removed_text_cells)
print(removed_text_cells)

# ---- EXPECTED OUTPUT ----
# FSR (m/s): text cells set to NaN: 15
# Flame Length: cells with a written unit converted to mm: 20
# removed_text_cells: 15 rows, CSV lines 388-402, "Vf0G/Vf1G = 0.92" ... "Vf0G/Vf1G = 1.20".


# %% Step 4c - Preprocessing: Yes/No columns -> 1/0
# 'Ignition': "Yes" -> 1, "No" -> 0 (some cells are "No " with a trailing space; trimmed first).
# 'Smoke/ Areosols': only "Yes" is ever written; an empty cell means "not reported", NOT "no",
#   so Yes -> 1 and empty stays NaN.

df["Ignition"] = df["Ignition"].str.strip().map({"Yes": 1.0, "No": 0.0})
df["Smoke/ Areosols"] = df["Smoke/ Areosols"].str.strip().map({"Yes": 1.0})
print(df["Ignition"].value_counts(dropna=False))
print(df["Smoke/ Areosols"].value_counts(dropna=False))

# ---- EXPECTED OUTPUT ----
# Ignition: 1.0 -> 3905, 0.0 -> 1182, no NaN.
# Smoke/ Areosols: 1.0 -> 90, NaN -> 4997.


# %% Step 4d - Preprocessing: category text columns -> cleaned text
# These are labels, not numbers, so they stay text. Cleaning: trim spaces, and make spellings that
# differ only by upper/lower case the same (e.g. "Open Flame" / "Open flame" / "open flame").
# Turning labels into numbers for machine learning (one-hot encoding) is done later, in the model step.

category_columns = ["Geometry of Sample", "Material of sample", "diluent", "Rig Name",
                    "Internal Geometry", "Facility", "Ignition Method"]
for c in category_columns:
    before = df[c].nunique()
    cleaned = df[c].str.strip()
    # use the most common spelling for each lower-case version
    most_common = cleaned.groupby(cleaned.str.lower()).agg(lambda s: s.value_counts().index[0])
    df[c] = cleaned.str.lower().map(most_common)
    print(f"{c}: {before} -> {df[c].nunique()} distinct values")

# ---- EXPECTED OUTPUT ----
# Geometry of Sample 4 -> 4, Material of sample 100 -> 100, diluent 4 -> 4, Internal Geometry 4 -> 4,
# Facility 7 -> 7 (nothing to merge).
# Rig Name 46 -> 42: "BASS-II"/"BASS-II " (trailing space), "SAFFIRE II"/"Saffire II",
#                    "SAFFIRE IV"/"Saffire IV", "SAFFIRE V"/"Saffire V".
# Ignition Method 7 -> 5: "Open Flame" / "Open flame" / "open flame" -> "Open Flame".


# %% Step 4e - Preprocessing: free-text columns are kept as text
# These describe the source or the set-up in words and are not model inputs as they are:
#   Article (MLA), Authors, DOI, Dimensions of sample (...), Internal Dimensions , Unnamed: 45.
# Their useful numbers are already in numeric columns (half_thickness, characteristic_length_m) or
# were extracted in Step 2 (D, H, T_f, T_amb). Only spaces are trimmed.

text_columns = [c for c in df.columns if c not in numeric_columns + ["FSR (m/s)", "Flame Length",
                "Ignition", "Smoke/ Areosols"] + category_columns]
for c in text_columns:
    df[c] = df[c].str.strip()
print("free-text columns:", text_columns)

print("\nfinal column types:")
print(df.dtypes.value_counts())
print("columns:", df.shape[1], "| rows:", df.shape[0])

# ---- EXPECTED OUTPUT ----
# free-text columns: the 6 listed above.
# final column types: float64 39 (35 from Step 4a + FSR, Flame Length, Ignition, Smoke)
#                     and 13 text (7 category + 6 free text; shown as "object" or "str" depending on
#                     your pandas version).  columns: 52 | rows: 5087


# %% Step 4f - Fill missing values with reasoned rules (as many rows as can be defended)
# Same idea as the professor's assumptions: when a value is missing, use what the TYPICAL or the
# SAME experiment tells us. Every filled cell is written into ONE new column, 'fill_notes', so any
# value can be traced and undone.
#
# What is NOT filled, and why:
#   - FSR (m/s): it is the answer the models predict. Filling it would grade a model on its own guess.
#   - HRR, Flame Length, Ignition Time/Power, Smoke: outcomes of the test, not inputs; not used.
#   - Statistical guesses (column mean, KNN, regression imputation): those belong INSIDE the model
#     training step, fitted on training rows only, or test rows would leak into training.
#
# Rule 1 - airflow = 0 for quiescent drop-tower tests.
#   If 'Flow Velocity (m/s)' is empty, the test ran in a drop tower, AND the paper records no airflow
#   for ANY of its rows, the experiment had no imposed flow (quiescent). Son & Ronney 2002 even says
#   "Quiescent" in its title, and the database's own Reynolds numbers for these rows use a 0.001 m/s
#   placeholder. Papers that record airflow for some rows (Takahashi 2007, Olson 2009, Bhattacharjee
#   BASS-II) are NOT filled: their missing rows could have any flow -> check those papers.
# Rule 2 - same paper, single value.
#   If a paper uses exactly ONE value of 'Rig Name', 'Internal Geometry' or 'Internal Dimensions ' in
#   its filled rows, its empty rows get that value (same paper = same apparatus).
# Rule 3 - same rig, single size.
#   If 'Internal Dimensions ' is still empty and the same 'Rig Name' has exactly ONE known size
#   anywhere in the database, use it.
# Rule 4 - chamber given only as a volume -> D = side of a cube with that volume.
#   "Free volume: 90 L" -> 0.448 m, "45 L chamber" -> 0.356 m, "1.1 m³" -> 1.032 m. A zeroth-order
#   size, like the professor's other assumptions: it says "big chamber", which is what D captures.

ARTICLE = "Article (MLA)"
df["fill_notes"] = ""

def note(mask, text):
    df.loc[mask, "fill_notes"] = (df.loc[mask, "fill_notes"] + "; " + text).str.lstrip("; ")

# Rule 1
paper_records_flow = df.groupby(ARTICLE)["Flow Velocity (m/s)"].transform(lambda s: s.notna().any())
quiescent = df["Flow Velocity (m/s)"].isna() & df["Facility"].eq("Drop Tower") & ~paper_records_flow
df.loc[quiescent, "Flow Velocity (m/s)"] = 0.0
df.loc[quiescent, "U_c_gap_flow_m_s"] = 0.0
note(quiescent, "Flow Velocity=0 (quiescent drop-tower test, paper records no flow)")
print("Rule 1 - airflow set to 0:", int(quiescent.sum()), "rows")

# Rule 2
for col in ["Rig Name", "Internal Geometry", "Internal Dimensions "]:
    only_value = df.groupby(ARTICLE)[col].transform(
        lambda s: s.dropna().iloc[0] if s.dropna().nunique() == 1 else np.nan)
    fill = df[col].isna() & only_value.notna()
    df.loc[fill, col] = only_value[fill]
    note(fill, f"{col.strip()} from same paper")
    print(f"Rule 2 - {col.strip()} filled from same paper:", int(fill.sum()), "rows")

# Rule 3
only_size = df.groupby("Rig Name")["Internal Dimensions "].transform(
    lambda s: s.dropna().iloc[0] if s.dropna().nunique() == 1 else np.nan)
fill = df["Internal Dimensions "].isna() & only_size.notna()
df.loc[fill, "Internal Dimensions "] = only_size[fill]
note(fill, "Internal Dimensions from same rig")
print("Rule 3 - Internal Dimensions filled from same rig:", int(fill.sum()), "rows")

# recompute D and H for rows whose dimensions were just filled (same rule as Step 2b)
new_D = df["D_wall_to_wall_m"].isna() & df["Internal Dimensions "].map(smallest_length_m).notna()
df.loc[new_D, "D_wall_to_wall_m"] = df.loc[new_D, "Internal Dimensions "].map(smallest_length_m)
print("D added from newly filled dimensions:", int(new_D.sum()), "rows")

# Rule 4
def cube_side_m(text):
    text = str(text)
    litres = re.search(r"([\d.]+)\s*L\b", text)
    cubic_m = re.search(r"([\d.]+)\s*m³", text)
    volume_m3 = float(litres.group(1)) / 1000 if litres else (float(cubic_m.group(1)) if cubic_m else np.nan)
    return volume_m3 ** (1 / 3)

from_volume = df["D_wall_to_wall_m"].isna() & df["Internal Dimensions "].map(cube_side_m).notna()
df.loc[from_volume, "D_wall_to_wall_m"] = df.loc[from_volume, "Internal Dimensions "].map(cube_side_m)
note(from_volume, "D = cube side of chamber volume")
print("Rule 4 - D from chamber volume:", int(from_volume.sum()), "rows")
print(df.loc[from_volume].groupby("Internal Dimensions ")["D_wall_to_wall_m"].first().round(3))

df["H_fuel_to_wall_m"] = df["D_wall_to_wall_m"] / 2          # keep H = D/2 for the new D values too

# ---- EXPECTED OUTPUT ----
# Rule 1 - airflow set to 0: 381 rows
# Rule 2 - Rig Name filled from same paper: 432 | Internal Geometry: 314 | Internal Dimensions: 20
#          (none of these 766 cells are in the 826 study rows - they complete the rest of the database)
# Rule 3 - Internal Dimensions filled from same rig: 0 rows   (Rule 2 already filled them; kept as
#          a safety net for future data)
# D added from newly filled dimensions: 20 rows
# Rule 4 - D from chamber volume: 24 rows  ->  1.1 m³ 1.032 | 45 L chamber 0.356 | Free volume: 90 L 0.448


# %% Step 4g - Corrections and values taken from the papers (checked by hand in the PDFs)
# Each fix below names the page / figure it comes from, so anyone can check it. Every fix also
# writes into 'fill_notes'. Rows are found by their CSV line number (= row index + 3) AND checked
# against the paper title, so a fix can never land on the wrong rows.
#
# 1. Takahashi et al. 2007, J. Jpn. Soc. Microgravity Appl. 24(3):225-230  (CSV lines 4217-4232)
#    The 16 rows with no airflow are the points of Fig. 5, "Experimental downward spread rate"
#    (e.g. 50% O2 in N2: 10.5 and 12.0 mm/s; 21% O2 in CO2: 0.1 mm/s). Section 4.1 says these are
#    NORMAL-GRAVITY downward tests with "no additional forced flow". The database marked them as
#    microgravity -> fix: Gravity = 1, Flow Velocity = 0 (no forced flow).
#
# 2. Bhattacharjee et al. 2016, Fire Safety J. 79:111-118  (CSV lines 185-195)
#    185-188 = the 4 BASS-II microgravity tests. Fig. 7a (p. 117) prints each test's opposed flow:
#              100 um -> 2.52 cm/s, 200 um -> 5 cm/s, 300 um -> 6.2 cm/s, 400 um -> 3.5 cm/s.
#              -> fix: Flow Velocity = -0.0252, -0.05, -0.062, -0.035 m/s (minus = opposed).
#    189-195 = the open red points of Fig. 8, "21% O2, 1 atm: Downward" - NORMAL-GRAVITY tests in the
#              lab, not on the ISS. -> fix: Gravity = 1, Flow Velocity = 0 (no forced flow).
#              (Their Rig Name / Internal Dimensions still say BASS-II / 76 mm duct, which is wrong
#               for lab tests; they leave the microgravity rows anyway.)
#
# 3. Olson & Miller 2009, Proc. Combust. Inst. 32:2445-2452  (CSV lines 3004-3014)
#    (The database cites it as "Combustion and Flame 156(9)" - the journal is wrong.)
#    The 11 rows with no airflow are the "0g quiescent" points of Fig. 6 (p. 2449), which plots
#    spread rate against %O2 under NORMOXIC conditions (pressure lowered so the O2 partial pressure
#    stays at 0.21 atm). Reading the database oxygen value / 0.21 as the %O2 of Fig. 6 reproduces all
#    11 points (18% -> 0.74 cm/s, 35% -> 2.8, 70% -> 3.6, 85% -> 4.2, 100% -> 6.1).
#    So the database stored the wrong oxygen AND pressure. -> fix:
#       Flow Velocity = 0 (quiescent);  O2 fraction X = database value / 0.21;
#       Pressure = 0.21 atm / X  (normoxic);  then the gas properties are recomputed (see 3b).
#
# 4. Li et al. 2021, Combust. Flame 227:39-51  (CSV lines 1725-1729)
#    Eq. (3), p. 42: the cold-flow speed between a baffle and the sample is
#       U_c = 1.5 * D^2 * D0 / ((D0 - D)^3 + D^3) * U_inf,   D0 = 7.6 cm (duct height).
#    -> fix: U_c_gap_flow_m_s from this formula instead of |U_inf|. (The paper uses it for Fig. 4b.)
#    The paper does NOT give a number for r, only its definition (p. 47), and does not state the
#    SIBAL thickness; it confirms SIBAL = 75% cotton / 25% fiberglass (p. 41).
#
# 5. Zhu et al. 2022, Microgravity Sci. Technol. 34:26 (CSV lines 5033-5035): the paper calls the drop-
#    tower tests a "microgravity quiescent air environment" -> airflow = 0 from Rule 1 is confirmed.
#    It does not give the chamber size, so D stays empty.
#
# 6. Vetturini et al. 2020 and Carney et al. 2021: both use the drop-tower flow tunnel of Olson &
#    Miller 2009, which says it was "previously described in" Olson 1991 (Combust. Sci. Technol.
#    76:233-249). None of these give the tunnel size, and the database lists two different sizes for
#    it (74 mm and 200 mm), so D stays empty. Carney's "GAP = 5-50 mm" is the spacing between fuel
#    pieces, not a wall distance.

def csv_rows(first, last, title_start):
    """index of CSV lines first..last, after checking they belong to the expected paper"""
    idx = df.index[(df.index + 3 >= first) & (df.index + 3 <= last)]
    assert df.loc[idx, ARTICLE].str.startswith(title_start).all(), f"lines {first}-{last} are not {title_start}"
    return idx

# 1. Takahashi 2007
t = csv_rows(4217, 4232, "Takahashi, Shuhei, et al. “Effect of Ambient")
df.loc[t, ["Gravity", "Flow Velocity (m/s)", "U_c_gap_flow_m_s"]] = [1.0, 0.0, 0.0]
note(t, "PAPER: normal-gravity downward test, no forced flow (Takahashi 2007 Fig. 5, Sec. 4.1)")

# 2. Bhattacharjee 2016
b = csv_rows(185, 188, "Bhattacharjee, Subrata, Matthew Laue")
bass_flow = {0.00005: -0.0252, 0.0001: -0.05, 0.00015: -0.062, 0.0002: -0.035}   # half-thickness -> flow
df.loc[b, "Flow Velocity (m/s)"] = df.loc[b, "half_thickness"].round(6).map(bass_flow)
df.loc[b, "U_c_gap_flow_m_s"] = df.loc[b, "Flow Velocity (m/s)"].abs()
note(b, "PAPER: opposed flow from Bhattacharjee 2016 Fig. 7a")
b1g = csv_rows(189, 195, "Bhattacharjee, Subrata, Matthew Laue")
df.loc[b1g, ["Gravity", "Flow Velocity (m/s)", "U_c_gap_flow_m_s"]] = [1.0, 0.0, 0.0]
note(b1g, "PAPER: normal-gravity downward test (Bhattacharjee 2016 Fig. 8)")

# 3. Olson & Miller 2009
o = csv_rows(3004, 3014, "Olson, Sandra L., et al. “Experimental Comparison")
X_true = df.loc[o, "Oxygen Concentration"] / 0.21
df.loc[o, "Oxygen Concentration"] = X_true.round(3)
df.loc[o, "Pressure (Pa)"] = (0.21 * 101325 / X_true).round(0)
df.loc[o, ["Flow Velocity (m/s)", "U_c_gap_flow_m_s"]] = [0.0, 0.0]
note(o, "PAPER: O2, pressure, flow corrected (Olson & Miller 2009 Fig. 6, 0g quiescent, normoxic)")

# 3b. recompute the gas properties of those 11 rows with the SAME rules the database uses
#     (checked on 4,600 N2-diluted rows at 293 K): M = 0.028 + 0.004 X, k = 0.0259 + 0.0004 X,
#     molar cp = 29.1 + 0.3 X, viscosity = 1.8324e-5 + 2.36e-7 X (fit, about 2% scatter),
#     ideal-gas density at 293 K, and Re based on the 0.001 m/s placeholder the database uses for
#     zero-flow rows.
X = df.loc[o, "Oxygen Concentration"]
M = 0.028 + 0.004 * X
rho = df.loc[o, "Pressure (Pa)"] * M / (8.314462618 * 293.0)
k = 0.0259 + 0.0004 * X
cp = (29.1 + 0.3 * X) / M
mu = 1.8324e-5 + 2.36e-7 * X
df.loc[o, "gas_M"] = M
df.loc[o, "gas_density_kg_m3"] = rho
df.loc[o, "gas_k"] = k
df.loc[o, "gas_cp_mass"] = cp
df.loc[o, "gas_alpha_m2_s"] = k / (rho * cp)
df.loc[o, "gas_nu_m2_s"] = mu / rho
df.loc[o, "Prandtl"] = (mu / rho) / (k / (rho * cp))
df.loc[o, "Reynolds"] = 0.001 * df.loc[o, "characteristic_length_m"] / (mu / rho)
df.loc[o, "Peclet"] = df.loc[o, "Reynolds"] * df.loc[o, "Prandtl"]
print(df.loc[o, ["Oxygen Concentration", "Pressure (Pa)", "gas_density_kg_m3", "FSR (m/s)"]].assign(
      csv_line=lambda x: x.index + 3).round(4))

# 4. Li 2021 - U_c from their Eq. (3)
li = csv_rows(1725, 1729, "Li, Yanjun, et al.")
D, D0 = df.loc[li, "D_wall_to_wall_m"], 0.076
U_inf = df.loc[li, "Flow Velocity (m/s)"].abs()
df.loc[li, "U_c_gap_flow_m_s"] = 1.5 * D**2 * D0 / ((D0 - D)**3 + D**3) * U_inf
note(li, "PAPER: U_c from Li 2021 Eq. (3), duct height 7.6 cm")
print(df.loc[li, ["Internal Dimensions ", "D_wall_to_wall_m", "Flow Velocity (m/s)", "U_c_gap_flow_m_s"]].round(4))

# 5. Zhu 2022 - confirmation only
z = csv_rows(5033, 5035, "Zhu, Feng, Xinyan Huang")
note(z, "PAPER: quiescent confirmed (Zhu 2022)")

print("\nrows changed in this step:", len(t) + len(b) + len(b1g) + len(o) + len(li))

# ---- EXPECTED OUTPUT ----
# Olson & Miller rows: O2 0.181 ... 1.000; pressure 117,563 Pa (at 18.1% O2) ... 21,278 Pa (at 100%);
#   density about 1.28 ... 0.28 kg/m3; FSR unchanged (0.0074 ... 0.061 m/s).
# Li rows: D 0.030 -> U_c 0.0495 m/s; D 0.040 -> 0.0989 m/s; D 0.075 (no baffles) -> 0.0912 m/s
#   (U_inf = 0.06 m/s; between closer baffles less air reaches the sample).
# rows changed in this step: 16 + 4 + 7 + 11 + 5 = 43
#
# Note on CSV lines 45-50 (Andracchio & Cochran 1974): supercritical O2 at 63 atm and 155 K. The
# database computed their gas density as an ideal gas (157 kg/m3), which is not accurate that close
# to oxygen's critical point (155 K, 50 atm). These 6 rows are vertical tests far outside every
# other condition; consider leaving them out of the models and say so in the write-up.


# %% Step 4h - What is still missing after filling and correcting? (same check as Step 3)
# Two counts are shown:
#   - study rows (flat, microgravity, FSR > 0)               -> rows the ML models can use
#   - equation test rows (study rows with non-zero airflow)  -> rows Eq. 1 / Eq. 2 are tested on
# Both are recomputed here, because Step 4g moved 23 rows to normal gravity and gave 4 rows an airflow.
# Quiescent rows (airflow = 0) have no flow direction, so neither equation applies to them, but the
# ML models can use them.

study_rows = (df["Geometry of Sample"].str.lower().eq("flat") & df["Gravity"].between(0, 0.01)
              & df["FSR (m/s)"].gt(0))
test_rows = study_rows & df["Flow Velocity (m/s)"].notna() & df["Flow Velocity (m/s)"].ne(0)
input_columns = ["Flow Velocity (m/s)", "D_wall_to_wall_m", "H_fuel_to_wall_m", "r_fuel_O2_mass_ratio",
                 "Pressure (Pa)", "Oxygen Concentration", "gas_density_kg_m3", "half_thickness",
                 "fuel_density_kg_m3", "T_f_flame_K", "T_amb_ambient_K"]
still_missing = pd.DataFrame({
    "missing, 826 study rows": df.loc[study_rows, input_columns].isna().sum(),
    "missing, 542 test rows": df.loc[test_rows, input_columns].isna().sum()})
print(still_missing)
print("\nstudy rows with every input above filled:",
      int(df.loc[study_rows, input_columns].notna().all(axis=1).sum()), "of", int(study_rows.sum()))
print("\nstudy rows still missing airflow, by paper (check these papers):")
print(df.loc[study_rows & df["Flow Velocity (m/s)"].isna(), ARTICLE].str[:70].value_counts())
print("\nstudy rows still missing D, by paper:")
print(df.loc[study_rows & df["D_wall_to_wall_m"].isna(), ARTICLE].str[:70].value_counts())

# ---- EXPECTED OUTPUT ----
# 826 study rows: Flow Velocity missing 38 (was 252), D and H missing 22 (was 33), everything else 0.
# 542 test rows: D and H missing 19, everything else 0.
# study rows with every input filled: 766 of 826  (was 544 before Step 4f).
# Still missing airflow: Takahashi 2007 (16), Olson 2009 (11), Bhattacharjee BASS-II (11).
# Still missing D: Vetturini 2019 (11), Carney 2021 (8), Zhu 2022 (3) - their papers do not give the
# chamber size in the database; Vetturini's paper does not state its tunnel size either.
#
# Note: gas_density_kg_m3 was computed by the database author with each row's start temperature.
# The 6 "T_init = -118 C" rows therefore have gas properties at about 155 K - check that paper.


# %% Step 5 - Save
df.to_csv(FOLDER / "Microgravity_Database_added_columns_preprocessed.csv", index=False)
removed_text_cells.to_csv(FOLDER / "preprocessing_removed_text_cells.csv", index=False)
term_check.to_csv(FOLDER / "equation_term_check.csv", index=False)
print("saved 3 files in", FOLDER)

# ---- EXPECTED OUTPUT ----
# saved 3 files: the processed database (5087 rows x 53 columns: 46 original + 6 new + fill_notes), the 15 removed FSR text cells,
# and the equation-term check table.
