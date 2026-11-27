from sklearn.metrics import f1_score

from contractguard.classifier import ClauseClassifier, default_classifier, template_holdout_split
from contractguard.dataset import generate
from contractguard.schemas import ALL_LABELS


def test_dataset_is_deterministic_and_balanced():
    a, b = generate(), generate()
    assert [r.text for r in a] == [r.text for r in b]
    assert len(a) >= 300
    assert {r.label for r in a} == set(ALL_LABELS)


def test_template_holdout_has_no_template_leakage():
    train, test = template_holdout_split(generate())
    assert not {r.template_id for r in train} & {r.template_id for r in test}
    assert {r.label for r in test} == set(ALL_LABELS)


def test_classifier_generalises_to_unseen_templates():
    train, test = template_holdout_split(generate())
    model = ClauseClassifier.train(train)
    pred = model.predict([r.text for r in test])
    assert f1_score([r.label for r in test], pred, average="macro") >= 0.85


def test_top_k_probabilities_are_sorted():
    top = default_classifier().top_k("This Agreement shall be governed by the laws of the State of New York.")
    assert top[0][0] == "governing_law"
    assert top[0][1] >= top[1][1] >= top[2][1]
