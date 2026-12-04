"""Generate samples/kavya_raman_resume.pdf - a FICTIONAL resume for demos, tests and evaluation.

Everything in it is made up: the person, the contact details (example.com is a reserved
domain, the phone number is all zeros) and the employers (Northwind Analytics and Contoso
are well-known fictional sample companies). Never commit a real resume.

Resumes are hard for retrieval: the person's name appears only once at the top, and
short section headings ("WORK EXPERIENCE") are separated from the bullets under them -
exactly what contextual chunk headers (step 12) are meant to fix.

Run:  python scripts/make_sample_resume.py
"""
from pathlib import Path

from fpdf import FPDF

OUTPUT = Path(__file__).resolve().parent.parent / "samples" / "kavya_raman_resume.pdf"

NAME = "KAVYA RAMAN"
TITLE = "Machine Learning Engineer"
CONTACT = "kavya.raman@example.com | +91 00000 00000 | Pune, India"
NOTICE = "Fictional sample resume for testing - all names, companies and contact details are made up."

# (heading, [(subheading or None, [lines])])
SECTIONS = [
    ("PROFESSIONAL SUMMARY", [(None, [
        "Machine Learning Engineer with 6 years of experience building search and recommendation "
        "systems. Specialises in retrieval-augmented generation (RAG), vector databases and MLOps. "
        "Enjoys turning research prototypes into reliable production services.",
    ])]),
    ("WORK EXPERIENCE", [
        ("Senior Machine Learning Engineer, Northwind Analytics | Jan 2023 - Present", [
            "- Leads a team of 4 engineers building the company's internal document search platform.",
            "- Cut average search latency from 900 ms to 250 ms by moving to an HNSW vector index.",
            "- Introduced offline evaluation with hit rate and MRR before every model release.",
        ]),
        ("Machine Learning Engineer, Contoso Ltd | Jul 2020 - Dec 2022", [
            "- Built a product recommendation model that increased click-through rate by 12%.",
            "- Set up the model training pipeline on Kubernetes with nightly retraining.",
            "- Mentored two interns on feature engineering and experiment tracking.",
        ]),
    ]),
    ("PROJECTS", [
        ("HelpDesk Copilot", [
            "- A RAG chatbot that answers IT support questions from 3,000 internal articles, "
            "with citations to the source article. Reduced support tickets by 30%.",
        ]),
        ("Invoice Reader", [
            "- An OCR and layout-model pipeline that extracts totals and due dates from scanned "
            "invoices with 95% accuracy.",
        ]),
    ]),
    ("SKILLS", [(None, [
        "Languages: Python, SQL, Go",
        "ML and data: PyTorch, scikit-learn, LangChain, ChromaDB, Spark",
        "Cloud and tools: AWS, Docker, Kubernetes, Git",
    ])]),
    ("EDUCATION", [(None, [
        "B.Tech in Computer Science, Example Institute of Technology, 2020",
    ])]),
]


def build(output: Path = OUTPUT) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", style="B", size=20)
    pdf.multi_cell(0, 10, NAME, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=13)
    pdf.multi_cell(0, 7, TITLE, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 6, CONTACT, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", style="I", size=9)
    pdf.multi_cell(0, 6, NOTICE, new_x="LMARGIN", new_y="NEXT")

    for heading, blocks in SECTIONS:
        pdf.ln(5)
        pdf.set_font("Helvetica", style="B", size=13)
        pdf.multi_cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        for sub, lines in blocks:
            if sub:
                pdf.ln(1)
                pdf.set_font("Helvetica", style="B", size=11)
                pdf.multi_cell(0, 7, sub, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=11)
            for line in lines:
                pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output))
    return output


if __name__ == "__main__":
    print(f"Wrote {build()}")
