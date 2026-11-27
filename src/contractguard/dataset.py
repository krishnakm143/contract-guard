"""Deterministic synthetic clause dataset.

Each clause type has several *templates*; each template uses inline alternations
(``[shall|will|agrees to]``) and slots (``{A}``, ``{days}``, ...) so that one template
yields many paraphrases. Every row records its ``template_id`` which lets the evaluator
hold out whole templates: the test set then contains phrasings the model has never
seen, which gives a far more honest accuracy figure than a random row split.

Run ``python -m contractguard.dataset`` to (re)write ``data/clauses.csv``.
"""
from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

PARTY_PAIRS = [
    ("Provider", "Customer"),
    ("Vendor", "Client"),
    ("Supplier", "Buyer"),
    ("Licensor", "Licensee"),
    ("the Company", "the Contractor"),
    ("Discloser", "Recipient"),
    ("the Employer", "the Employee"),
    ("Service Provider", "Subscriber"),
]
NUM_WORDS = {
    5: "five", 7: "seven", 10: "ten", 14: "fourteen", 15: "fifteen", 30: "thirty",
    45: "forty-five", 60: "sixty", 90: "ninety", 1: "one", 2: "two", 3: "three",
    6: "six", 12: "twelve", 18: "eighteen", 24: "twenty-four", 36: "thirty-six", 72: "seventy-two",
}
STATES = ["Delaware", "New York", "California", "Texas", "England and Wales", "Ontario",
          "the State of Washington", "Illinois", "Singapore", "Massachusetts"]
CITIES = ["Wilmington", "New York County", "San Francisco", "Austin", "London", "Toronto",
          "Seattle", "Chicago", "Singapore", "Boston"]

TEMPLATES: dict[str, list[str]] = {
    "indemnification": [
        "{A} [shall|will|agrees to] [defend, indemnify and hold harmless|indemnify, defend and hold harmless] {B} and its "
        "[officers, directors and employees|affiliates, officers and agents] from and against any and all "
        "[claims, losses, damages, liabilities, costs and expenses|third-party claims, damages and reasonable attorneys' fees] "
        "arising out of [or relating to ]{A}'s [breach of this Agreement|negligence or willful misconduct|violation of applicable law].",
        "Each party (the \"Indemnifying Party\") [shall|will] indemnify the other party (the \"Indemnified Party\") against "
        "[all losses|any damages, costs and expenses] resulting from a third-party claim [alleging|asserting] that the Indemnifying "
        "Party [breached its obligations hereunder|infringed any intellectual property right]. The Indemnified Party [shall|must] "
        "[promptly notify|give prompt written notice to] the Indemnifying Party of any such claim.",
        "{A} [will|shall] defend any [suit|action|proceeding] brought against {B} to the extent it is based on a claim that the "
        "[Services|Software|Deliverables] infringe a [patent, copyright or trademark|third party's intellectual property rights], "
        "and [will|shall] pay any [damages finally awarded|settlement amounts approved by {A}] in connection therewith.",
        "[Indemnity.|Indemnification.] {A} [agrees to|shall] hold {B} harmless from [any|all] [liability|losses] [incurred|suffered] "
        "as a result of [claims by third parties|any personal injury or property damage] caused by {A}[, its subcontractors or "
        "personnel|]. The obligations in this Section [survive|shall survive] termination of this Agreement.",
        "The indemnifying party's obligations are conditioned on the indemnified party (a) providing [prompt|timely] written "
        "notice of the claim, (b) granting [sole|exclusive] control of the defense and settlement, and (c) providing "
        "[reasonable cooperation|all reasonable assistance] at the indemnifying party's expense.",
    ],
    "limitation_of_liability": [
        "In no event [shall|will] [either party|{A}]'s aggregate liability arising out of or related to this Agreement exceed "
        "the [total fees paid|amounts paid or payable] by {B} [in the {months_w} ({months}) months|during the {months_w} ({months}) "
        "month period] preceding the event giving rise to the claim.",
        "[Neither party|{A}] [shall|will] be liable for any [indirect, incidental, special, consequential or punitive damages|"
        "lost profits, loss of revenue, or consequential damages], [even if advised of the possibility of such damages|however "
        "caused and under any theory of liability].",
        "{A}'s [total|cumulative] liability [under this Agreement|for all claims] [shall|will] be limited to [the greater of "
        "${amount} or the fees paid in the prior twelve (12) months|${amount}|direct damages not exceeding the fees paid hereunder].",
        "[Limitation of Liability.|Liability Cap.] [Except for breaches of confidentiality or indemnification obligations|"
        "Except in cases of gross negligence or fraud], the maximum liability of [each party|{A}] [shall|will] not exceed "
        "[the fees paid in the {months_w} ({months}) months prior to the claim|${amount}].",
        "{A}'s liability for [any breach of this Agreement|damages of any kind] [shall be unlimited|shall not be limited in "
        "any way] and [shall include|will extend to] [all direct, indirect and consequential damages|lost profits and "
        "consequential losses].",
    ],
    "termination": [
        "[Either party|Each party] may terminate this Agreement [upon|on] {days_w} ({days}) days' [prior |]written notice "
        "[if the other party materially breaches this Agreement|in the event of a material breach] and [fails to cure|does not "
        "remedy] such breach within [that period|the notice period].",
        "{A} may terminate this Agreement [at any time|for convenience|for any reason or no reason] [upon|by giving] {days_w} "
        "({days}) days' [written notice|notice in writing] to {B}.",
        "This Agreement may be terminated [immediately|forthwith] by either party [if the other party becomes insolvent|upon "
        "the other party's bankruptcy, insolvency or assignment for the benefit of creditors].",
        "Upon [termination or expiration|any termination] of this Agreement, {B} [shall|will] [cease all use of|immediately stop "
        "using] the [Services|Software|Confidential Information] and [return or destroy|promptly return] all materials of {A}, "
        "and any [accrued payment obligations|fees owed] [shall survive|will become immediately due].",
        "[Termination.|Term and Termination.] [The Company|{A}] may terminate [the Employee's employment|this engagement] "
        "[with or without cause|for cause or without cause] [at any time|upon notice]. [Sections relating to confidentiality "
        "and payment shall survive termination.|Provisions that by their nature should survive will survive.]",
    ],
    "auto_renewal": [
        "This Agreement [shall|will] [automatically renew|renew automatically] for successive [{months_w} ({months}) month|"
        "one (1) year] [periods|renewal terms] unless either party [provides|gives] written notice of non-renewal at least "
        "{days_w} ({days}) days [before|prior to] the end of the then-current term.",
        "[Following|After] the Initial Term, the [subscription|Agreement] [will|shall] continue [on a month-to-month basis|for "
        "additional renewal terms] [until cancelled|unless terminated] by either party [upon|with] {days_w} ({days}) days' notice.",
        "The [Subscription Term|Term] [shall|will] be [automatically extended|extended automatically] for [an additional|a "
        "further] [renewal term|period equal to the initial term] unless {B} [cancels|notifies {A} of its intent not to renew] "
        "[no later than|at least] {days_w} ({days}) days before [expiration|the renewal date].",
        "[Renewal.|Auto-Renewal.] Unless [otherwise agreed|terminated earlier], the term [will|shall] [roll over|renew] "
        "[automatically|without further action] [each year|for successive annual periods] and fees for any renewal term "
        "[may increase|will be adjusted] by up to [{pct}%|the then-current list price].",
        "This [Order Form|Agreement] [is an evergreen agreement|renews on an evergreen basis] and [will|shall] continue "
        "[in effect|in full force] for consecutive renewal periods [without the need for|absent] any further action by the parties.",
    ],
    "governing_law": [
        "This Agreement [shall|will] be governed by and construed in accordance with the laws of {state}, without regard to "
        "[its conflict of laws principles|any choice of law rules].",
        "[Any dispute|All disputes] arising out of or relating to this Agreement [shall|will] be [resolved|heard] exclusively "
        "in the [state or federal courts|courts] located in {city}, and each party [irrevocably submits|consents] to the "
        "[jurisdiction|personal jurisdiction] of such courts.",
        "[Governing Law.|Governing Law and Venue.] The [laws of {state}|substantive law of {state}] [govern|shall govern] "
        "this Agreement[, excluding the United Nations Convention on Contracts for the International Sale of Goods|].",
        "[Any controversy|Any claim] [arising under|in connection with] this Agreement [shall|will] be [finally settled|"
        "resolved] by [binding arbitration|arbitration] administered [in {city}|under the rules of the applicable arbitration "
        "body], and judgment on the award may be entered in any court of competent jurisdiction. [The law of {state} applies.|"
        "This Agreement is governed by the law of {state}.]",
        "The parties agree that [venue|exclusive venue] for [any action|any legal proceeding] [shall|will] lie in {city} and "
        "that the [laws|internal laws] of {state} [shall|will] [apply|control].",
    ],
    "confidentiality": [
        "{B} [shall|will] [hold|keep] all Confidential Information [in strict confidence|in confidence] and [shall|will] not "
        "[disclose|reveal] it to any third party [or use it for any purpose other than performing this Agreement|except to "
        "its employees with a need to know].",
        "\"Confidential Information\" [means|includes] all [non-public|proprietary] information disclosed by {A}, but does not "
        "include information that (a) is or becomes [publicly available|generally available to the public] through no fault of "
        "{B}, (b) was [already known|rightfully in the possession of] {B}, or (c) is independently developed [without use of "
        "the Confidential Information|by {B}].",
        "The [receiving party|Recipient] [shall|will] protect the [disclosing party's|other party's] Confidential Information "
        "using [at least the same degree of care it uses for its own|no less than reasonable care] and [shall|will] [promptly "
        "return or destroy|return] it upon request. These obligations [continue|survive] for {years_w} ({years}) years "
        "[after termination|following disclosure].",
        "[Confidentiality.|Non-Disclosure.] [Each party|{B}] [acknowledges|agrees] that it may receive [trade secrets and "
        "other proprietary information|confidential business information] and [shall|will] not disclose such information "
        "[except as required by law|unless compelled by a court order], [provided that|in which case] it [gives|provides] "
        "prompt notice to {A}.",
        "The obligations of confidentiality [set forth herein|under this Section] [shall|will] survive [in perpetuity|"
        "indefinitely] and [shall|will] [bind|apply to] {B}'s [employees, agents and contractors|representatives].",
    ],
    "ip_assignment": [
        "{B} [hereby assigns|agrees to assign] to {A} all right, title and interest in and to [any and all|all] [inventions, "
        "works of authorship and developments|Work Product and Deliverables] [created|conceived or reduced to practice] "
        "[in the course of the engagement|during the term of this Agreement].",
        "All [intellectual property|Work Product] [developed|created] by {B} [under this Agreement|in performing the Services] "
        "[shall be|will be deemed] [works made for hire|\"work made for hire\"] [owned exclusively by|and the sole property of] "
        "{A}[, and to the extent not a work made for hire, is hereby assigned to {A}|].",
        "{B} [shall|will] [execute all documents|take all actions] reasonably requested by {A} to [perfect|record and enforce] "
        "{A}'s [ownership of|rights in] the [assigned inventions|Intellectual Property], and [hereby appoints|irrevocably "
        "appoints] {A} as its attorney-in-fact for such purpose.",
        "[Intellectual Property.|Ownership of Inventions.] {B} [assigns|hereby assigns] to {A} all inventions [conceived|"
        "developed] [whether or not during working hours|regardless of whether Company resources were used], including any "
        "[prior inventions|improvements to prior inventions] [not listed in Exhibit A|incorporated into Company products].",
        "{A} [retains|shall retain] all [ownership|rights] in its [pre-existing intellectual property|Background IP] and "
        "[grants|hereby grants] {B} a [non-exclusive|limited, non-transferable] license to use [it|such Background IP] "
        "solely [to receive the Services|for its internal business purposes].",
    ],
    "non_compete": [
        "During [the term of this Agreement|employment] and for {months_w} ({months}) months thereafter, {B} [shall|will] not "
        "[directly or indirectly|either directly or indirectly] [engage in|participate in] any business that competes with {A} "
        "[within {miles} miles of any office of {A}|in the {region}].",
        "{B} [agrees|covenants] not to [solicit|induce or attempt to induce] any [employee or customer|client or employee] of "
        "{A} to [leave|terminate its relationship with] {A} for a period of {years_w} ({years}) years following [termination|"
        "the end of the engagement].",
        "[Non-Competition.|Restrictive Covenant.] For {years_w} ({years}) years after [separation|termination of employment], "
        "{B} [shall|will] not [work for|provide services to|own or operate] any competitor of {A} [anywhere in the world|"
        "worldwide|in any country where {A} does business].",
        "{B} [acknowledges|agrees] that the restrictions in this Section are [reasonable in scope, duration and geography|"
        "necessary to protect {A}'s goodwill and trade secrets] and that [a breach would cause irreparable harm|{A} may seek "
        "injunctive relief for any breach of these covenants].",
        "{B} [shall|will] not, [without the prior written consent of {A}|during the Restricted Period], [accept employment "
        "with|become engaged by] any [competing business|direct competitor] [listed in Schedule B|that offers products "
        "substantially similar to {A}'s].",
    ],
    "payment_terms": [
        "{B} [shall|will] pay all [undisputed invoices|fees] within {days_w} ({days}) days [of the invoice date|after receipt "
        "of invoice]. [Late payments|Overdue amounts] [shall|will] accrue interest at [{pct_small}% per month|the lesser of "
        "{pct_small}% per month or the maximum rate permitted by law].",
        "[Fees.|Fees and Payment.] {B} [agrees to pay|shall pay] {A} the fees set forth in [the Order Form|Exhibit B] "
        "[annually in advance|monthly in arrears|quarterly in advance]. All fees are [non-refundable|non-cancellable] and "
        "exclusive of [taxes|applicable sales, use and value-added taxes].",
        "[Compensation.|Salary.] The Employer [shall|will] pay the Employee a [base salary|gross annual salary] of "
        "${salary} per year, [payable|paid] in [accordance with the Employer's standard payroll practices|equal "
        "installments on a bi-weekly basis], [less applicable withholdings|subject to required deductions].",
        "If {B} [fails to pay|does not pay] any amount when due, {A} may [suspend the Services|suspend performance] "
        "[upon|after] {days_w} ({days}) days' notice [until payment is received|until all overdue amounts are paid in full], "
        "and {B} [shall|will] reimburse [reasonable collection costs|all costs of collection, including attorneys' fees].",
        "{A} [will|shall] invoice {B} [upon completion of each milestone|monthly], and [payment|each invoice] [is due|shall "
        "be payable] [net {days}|within {days_w} ({days}) days] by [wire transfer|ACH or wire transfer] to the account "
        "designated by {A}.",
    ],
    "data_protection": [
        "{A} [shall|will] process Personal Data [only on the documented instructions of {B}|solely for the purpose of "
        "providing the Services] and in compliance with [applicable Data Protection Laws|the GDPR and all applicable "
        "privacy laws].",
        "{A} [shall|will] [notify|inform] {B} [without undue delay|within {hours} hours] [after becoming aware of|upon "
        "discovering] a Personal Data Breach and [shall|will] provide [reasonable assistance|all information reasonably "
        "required] to [mitigate|remediate] the breach.",
        "{A} [shall|will] implement [appropriate technical and organizational measures|industry-standard administrative, "
        "physical and technical safeguards] to protect Personal Data against [unauthorized access, loss or disclosure|"
        "accidental or unlawful destruction].",
        "[Data Protection.|Data Processing.] The parties [shall|will] enter into the Data Processing Addendum attached as "
        "[Exhibit C|Schedule 2], which [governs|shall govern] {A}'s processing of [personal data|Customer Personal Data] "
        "[including sub-processors and international transfers|and the use of sub-processors].",
        "{A} [shall|will] not [transfer Personal Data outside the jurisdiction|engage any sub-processor] without {B}'s "
        "[prior written consent|prior authorization] and [shall|will] [delete or return|return or securely delete] all "
        "Personal Data [upon termination|at the end of the provision of the Services].",
    ],
    "warranty": [
        "{A} [represents and warrants|warrants] that the [Services|Software|Deliverables] [will perform materially in "
        "accordance with the Documentation|will be performed in a professional and workmanlike manner] [for a period of "
        "{days_w} ({days}) days|during the Term].",
        "EXCEPT AS EXPRESSLY [PROVIDED|SET FORTH] HEREIN, THE [SERVICES ARE|SOFTWARE IS] PROVIDED \"AS IS\" AND {A_UP} "
        "[DISCLAIMS ALL|EXPRESSLY DISCLAIMS ANY AND ALL] [OTHER |]WARRANTIES, [EXPRESS OR IMPLIED|WHETHER EXPRESS, IMPLIED OR "
        "STATUTORY], INCLUDING [ANY WARRANTIES OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE|IMPLIED WARRANTIES OF "
        "MERCHANTABILITY, TITLE AND NON-INFRINGEMENT].",
        "[Warranties.|Representations and Warranties.] Each party [represents and warrants|warrants] that it [has full "
        "power and authority to enter into this Agreement|is duly organized and in good standing] and that its performance "
        "[will not violate|does not conflict with] any other agreement to which it is a party.",
        "{B}'s [sole and exclusive remedy|exclusive remedy] for breach of the [foregoing warranty|warranty in this Section] "
        "[shall be|will be] for {A} to [re-perform the non-conforming Services|repair or replace the defective Deliverable] "
        "or, [if that is not commercially reasonable|failing that], refund the fees paid for it.",
        "{A} [warrants|represents] that the [Software|Deliverables] [will not contain|are free of] [any viruses, malware or "
        "other harmful code|any open source components that would require disclosure of {B}'s source code].",
    ],
    "assignment": [
        "Neither party may assign [or transfer |]this Agreement [or any rights hereunder |]without the prior written consent "
        "of the other party, [which shall not be unreasonably withheld|except to a successor in a merger or acquisition].",
        "{A} may [freely |]assign this Agreement [at any time|in whole or in part] without the consent of {B}[, including "
        "to any affiliate or acquirer|].",
        "[Assignment.|Assignment and Delegation.] {B} [shall|will] not [assign, delegate or subcontract|transfer or delegate] "
        "any of its obligations [under this Agreement|hereunder] without {A}'s [prior written approval|express written "
        "consent], and any attempted assignment in violation hereof [shall be|is] [null and void|void].",
        "This Agreement [shall be|will be] binding upon and inure to the benefit of the parties and their [respective "
        "successors and permitted assigns|successors and assigns].",
        "Either party may assign this Agreement [without consent |]to [an affiliate|a successor] in connection with a "
        "[merger, acquisition or sale of all or substantially all of its assets|change of control], [provided that|so long "
        "as] the assignee [agrees in writing to be bound by|assumes all obligations under] this Agreement.",
    ],
    "other": [
        "All notices under this Agreement [shall|must] be in writing and [shall be|will be deemed] [given|delivered] when "
        "[delivered personally|sent by certified mail, return receipt requested|sent by recognized overnight courier] to the "
        "address [set forth above|designated by the receiving party].",
        "This Agreement [constitutes|represents] the entire agreement between the parties [with respect to its subject "
        "matter|concerning the subject matter hereof] and [supersedes|replaces] all prior [agreements, proposals and "
        "understandings|negotiations and representations], whether written or oral.",
        "If any provision of this Agreement is held [invalid or unenforceable|to be unenforceable], the remaining "
        "provisions [shall|will] remain in full force and effect[, and the invalid provision shall be modified to the "
        "minimum extent necessary|].",
        "This Agreement may be executed in [counterparts|any number of counterparts], each of which [shall be|is] deemed an "
        "original, and [electronic signatures|signatures delivered by PDF] [shall be|are] [treated as originals|binding].",
        "[Force Majeure.|Excused Performance.] Neither party [shall|will] be liable for [any delay or failure to perform|"
        "failure to perform] [caused by|resulting from] events beyond its reasonable control, including [acts of God, fire, "
        "flood, war or pandemic|natural disasters, strikes or governmental action].",
        "{A} [shall|will] provide the [Services|Deliverables] described in [each Statement of Work|the applicable Order Form] "
        "[in accordance with the Service Level Agreement|using qualified personnel], and {B} [shall|will] provide "
        "[reasonable cooperation|timely access to information and systems].",
    ],
}

HEADINGS: dict[str, list[str]] = {
    "indemnification": ["Indemnification", "Indemnity", "Defense and Indemnification"],
    "limitation_of_liability": ["Limitation of Liability", "Liability", "Limitations"],
    "termination": ["Termination", "Term and Termination", "Effect of Termination"],
    "auto_renewal": ["Renewal", "Term and Renewal", "Automatic Renewal"],
    "governing_law": ["Governing Law", "Jurisdiction", "Dispute Resolution"],
    "confidentiality": ["Confidentiality", "Confidential Information", "Non-Disclosure"],
    "ip_assignment": ["Intellectual Property", "Ownership", "Assignment of Inventions"],
    "non_compete": ["Non-Competition", "Restrictive Covenants", "Non-Solicitation"],
    "payment_terms": ["Fees and Payment", "Payment Terms", "Compensation"],
    "data_protection": ["Data Protection", "Privacy and Security", "Personal Data"],
    "warranty": ["Warranties", "Representations and Warranties", "Disclaimer"],
    "assignment": ["Assignment", "Successors and Assigns", "Transfer"],
    "other": ["Notices", "Entire Agreement", "Miscellaneous", "Severability", "General"],
}

_ALT = re.compile(r"\[([^\[\]]*)\]")


@dataclass(frozen=True)
class LabeledClause:
    text: str
    label: str
    template_id: str


def _expand(template: str, rng: random.Random) -> str:
    a, b = rng.choice(PARTY_PAIRS)
    days = rng.choice([5, 7, 10, 14, 15, 30, 45, 60, 90])
    months = rng.choice([1, 3, 6, 12, 18, 24])
    years = rng.choice([1, 2, 3])
    slots = {
        "A": a, "B": b, "A_UP": a.upper(),
        "days": days, "days_w": NUM_WORDS[days],
        "months": months, "months_w": NUM_WORDS[months],
        "years": years, "years_w": NUM_WORDS[years],
        "hours": rng.choice([24, 48, 72]),
        "state": rng.choice(STATES), "city": rng.choice(CITIES),
        "amount": f"{rng.choice([50, 100, 250, 500, 1000]):,},000",
        "salary": f"{rng.randrange(80, 220, 5)},000",
        "pct": rng.choice([3, 5, 7, 10]), "pct_small": rng.choice([1, 1.5, 2]),
        "miles": rng.choice([25, 50, 100]), "region": rng.choice(["United States", "European Union", "Territory"]),
    }
    text = template
    while _ALT.search(text):  # resolve innermost alternations first
        text = _ALT.sub(lambda m: rng.choice(m.group(1).split("|")), text)
    text = text.format(**slots)
    text = re.sub(r"\s{2,}", " ", text).strip()
    # Sentence-initial "the Company" -> "The Company"
    return text[0].upper() + text[1:]


def generate(n_per_class: int = 24, seed: int = 7) -> list[LabeledClause]:
    """Generate ``n_per_class`` clauses per label (13 labels -> 312 rows at the default)."""
    rng = random.Random(seed)
    rows: list[LabeledClause] = []
    for label, templates in TEMPLATES.items():
        for i in range(n_per_class):
            t_idx = i % len(templates)
            text = _expand(templates[t_idx], rng)
            if rng.random() < 0.45:  # some clauses carry a heading, like real contracts
                text = f"{rng.choice(HEADINGS[label])}. {text}"
            rows.append(LabeledClause(text=text, label=label, template_id=f"{label}:{t_idx}"))
    return rows


def write_csv(path: Path, rows: list[LabeledClause]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "template_id", "text"])
        for r in rows:
            w.writerow([r.label, r.template_id, r.text])


def main() -> None:
    from .paths import DATA_DIR

    rows = generate()
    out = DATA_DIR / "clauses.csv"
    write_csv(out, rows)
    print(f"wrote {len(rows)} labeled clauses -> {out}")


if __name__ == "__main__":
    main()
