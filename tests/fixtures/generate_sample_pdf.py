"""Generate the tiny synthetic multi-page test PDF in tests/fixtures/sample_manual.pdf."""

import html
from pathlib import Path

import pymupdf

OUTPUT_PATH = Path(__file__).resolve().parent / "sample_manual.pdf"

PAGES: list[str] = [
    # Page 1: Short cover page (< 1 chunk)
    (
        "Backcountry Camp Handbook\n"
        "Synthetic Test Manual — Version 1.0\n\n"
        "A compact, license-free reference created for testing AskAvatar's "
        "ingestion, chunking, indexing, and retrieval pipeline."
    ),
    # Page 2: Intentionally blank (tests needs_inspection=True and 0 chunks)
    "",
    # Page 3: Long page (> 1,600 chars) on Topic A (Solar Power & Batteries)
    (
        "Section 1: Portable Solar Power and Battery Care\n\n"
        "Portable folding solar panels provide reliable daytime charging when camped far "
        "from grid power. For maximum harvest, angle the panel between 30 and 45 degrees "
        "facing true south in the northern hemisphere, and wipe dust or morning dew from "
        "the surface with a soft microfiber cloth before peak midday sunlight.\n\n"
        "Most modern camp power stations use lithium iron phosphate (LiFePO4) cells. "
        "LiFePO4 batteries tolerate thousands of charge cycles and maintain a steady "
        "voltage curve until nearly depleted. For long-term storage between trips, leave "
        "the battery pack around 50 to 60 percent state of charge in a cool, dry closet "
        "rather than storing it completely full or completely empty.\n\n"
        "Cold weather requires special care when recharging lithium batteries. Although a "
        "battery pack can safely discharge in sub-freezing temperatures, you should never "
        "charge a standard LiFePO4 battery below 0 degrees Celsius (32 degrees Fahrenheit) "
        "unless it includes an active internal self-heating pad. Charging frozen cells "
        "causes permanent lithium plating and permanently reduces usable capacity.\n\n"
        "Always route cables so connectors stay off wet ground, and avoid draping a "
        "jacket or sleeping bag over the power station vents while the inverter is under "
        "load. Overheating triggers thermal shutdown and shortens component lifespan. "
        "Before breaking camp, unplug the solar lead first, coil the cable loosely without "
        "sharp kinks, and inspect the Anderson or XT60 plug for grit or bent pins. "
        "Keeping a small digital watt-meter inline helps verify whether a sudden drop in "
        "charging speed comes from partial tree shade, a loose adapter, or high panel heat."
    ),
    # Page 4: Distinct prose on Topic B (Water Filtration & Boiling)
    (
        "Section 2: Field Water Filtration and Boiling\n\n"
        "Clear mountain streams can still carry protozoa such as Giardia and Cryptosporidium "
        "as well as waterborne bacteria. A hollow-fiber squeeze filter with a 0.1-micron "
        "pore size removes bacteria and protozoa mechanically without leaving a chemical "
        "aftertaste. Collect raw water from a flowing section away from shoreline silt so "
        "suspended sediment does not clog the hollow fibers prematurely.\n\n"
        "If flow slows to a trickle during a trip, backflush the cartridge using the "
        "included syringe filled with clean, already-filtered water. Push water backward "
        "through the clean outlet port with steady pressure until the runoff looks clear.\n\n"
        "Protect hollow-fiber filters from freezing temperatures. Trapped moisture inside "
        "microscopic fibers expands when frozen and can fracture the membrane invisibly, "
        "making the filter unsafe even if the outer casing looks intact. On cold nights, "
        "shake out excess water, seal the filter in a zip bag, and sleep with it inside "
        "your sleeping bag.\n\n"
        "When chemical or mechanical filtration is unavailable, bring water to a full "
        "rolling boil for at least 1 minute at sea level, or 3 minutes at elevations "
        "above 2,000 meters (6,500 feet) to neutralize pathogens safely."
    ),
    # Page 5: Formatting edge cases (Unicode punctuation, extra whitespace, worksheet lines)
    (
        "Section 3: Trip Readiness Worksheet — Edge Cases\n\n"
        "“Prepare once, check twice” — use this quick log before departure.\n\n"
        "Camp Location:    ________________________________________\n"
        "Emergency Contact: _______________________________________\n"
        "Notes:\n"
        "  • Verify headlamp spares   and   first-aid kit seals.\n"
        "  • Pack out all trash — leave no trace."
    ),
]


def build_sample_pdf(output_path: Path = OUTPUT_PATH) -> Path:
    """Create the deterministic 5-page synthetic test PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for text in PAGES:
            page = doc.new_page(width=612, height=792)  # US Letter
            if text:
                rect = pymupdf.Rect(54, 54, 558, 738)
                paragraphs = "".join(
                    f"<p>{html.escape(block).replace(chr(10), '<br/>')}</p>"
                    for block in text.split("\n\n")
                )
                css = "body { font-family: sans-serif; font-size: 11pt; line-height: 1.35; }"
                spare, _ = page.insert_htmlbox(rect, f"<body>{paragraphs}</body>", css=css)
                if spare < 0:
                    raise RuntimeError("Sample PDF page text overflowed its text box")
        doc.subset_fonts()
        doc.save(output_path, deflate=True, clean=True, garbage=4)
    finally:
        doc.close()
    return output_path


if __name__ == "__main__":
    path = build_sample_pdf()
    print(f"Generated {path} ({path.stat().st_size:,} bytes)")
