"""Checkpoint 3 - keyword-rules baseline for the NoorPay complaint triage.

Ordered bilingual regex rules with urgency based on taxonomy.md.
Confidence is a rule strength heuristic, not a calibrated probability.

Usage:
    python -m src.baseline_keywords                 # measures on dev.jsonl
    python -m src.baseline_keywords --split train   # sanity check on the data used to write the rules
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

CATEGORIES = [
    "transfer_problem",
    "card_problem",
    "fee_dispute",
    "account_access",
    "suspected_fraud",
    "other",
]
TEAM = {
    "transfer_problem": "payments",
    "card_problem": "cards",
    "fee_dispute": "billing",
    "account_access": "accounts",
    "suspected_fraud": "fraud",
    "other": "general",
}


# --------------------------------------------------------------------------- text
def normalize(text: str) -> str:
    """Lowercase, remove Arabic diacritics/tatweel, unify alef/yaa/taa-marbuta."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)  # diacritics + tatweel
    t = re.sub(r"[\u0623\u0625\u0622]", "\u0627", t)  # alef variants -> alef
    t = t.replace("\u0649", "\u064a").replace(
        "\u0629", "\u0647"
    )  # alef maqsura, taa marbuta
    t = t.replace("\u2019", "'")
    return t


def _r(pattern: str) -> re.Pattern:
    return re.compile(normalize(pattern))


# --------------------------------------------------------------------------- rules
# Each rule = (category, regex or function, strength). Order matters: first match wins.
# strength is used for the baseline confidence: "strong" = very specific cue.
# Fraud is a category decision. Urgency and routing are applied afterwards.
# Keep the patterns grouped by meaning so the rules can be explained and tested.
ITEM_EN = r"(?:card|phone|wallet|mobile|device)\b(?! (?:number|pin|details|in the app))"
ITEM_AR = r"(?:بطاق|كارط|كارت|هاتف|تليفون|تلفون|فون|بورطابل|بزطام|محفظ|حقيب|ساك)"
LOST_AR = r"(?:سرق|مسروق|ضاع|ضيع|ضايع|مفقود|فقدت|خليت|ماشي معايا|ما كايناش|\bداو مني|ما ?(?:قدرتش|نقدرش) نلق|ما جبرت)"

# A lost device can be reported without using the words "lost" or "stolen".
LOSS = _r(
    r"stolen|stole\b|theft|thief|mugged|robbed|misplaced|gone missing|تسرق|مسروق|للسرقه|تشفرت|تم السرقه|تقرير الشرطه"
    r"|(?:forgot|left|mislaid) my (?:mobile |cell )?phone|(?:find|locate|retrieve) my (?:phone|card)\b(?! (?:number|pin|details|in the app))"
    r"|(?:phone|wallet) (?:fell out|was left)|نسيت (?:ال)?(?:هاتف|تليفون)|تليفوني مشي|ما كانش عندي التلفون"
    r"|\b(?:lost|left behind|left my|without my|no longer have|can'?t find|cannot find|don'?t have my)"
    r"(?: (?:track of|the|my|cell|credit|debit|mobile|bank|physical|access to)){0,3} "
    + ITEM_EN
    + r"|"
    + ITEM_EN
    + r" (?:is |was |has been |got )?(?:lost|gone|missing|taken|left behind|left at)"
    r"|" + LOST_AR + r".{0,40}" + ITEM_AR + r"|" + ITEM_AR + r".{0,40}" + LOST_AR
)

# Strong signals can be enough on their own.
SECURITY = _r(
    r"fraud|scam|hack|compromis|unau?thori[sz]ed|without (?:my )?consent|skimm|clone|copy of my card|security breach|suspicious of my card|money (?:is )?missing from my account"
    r"|freez|froze my account|\bblock my (?:card|account)|without my (?:knowledge|permission|consent|authori[sz]ation)"
    r"|(?:someone|somebody|people).{0,35}(?:using|used|use my|making|taken|made|took|withdr|access|charged|spent|paid|ordered|got my)"
    r"|(?:used|made) by (?:someone|somebody)|card was used.{0,60}never been"
    r"|احتيال|نصب|نصاب|تستعملت بطريقه مامزياناش|اختراق|مخترق|تختارق|جمد|تجميد|غير مصرح|بلا (?:اذن|علمي|موافقتي)|نون اوطوريزي|ماوطوريزيش"
    r"|شي (?:حد|واحد)\b.{0,35}(?:يستعمل|استعمل|استخدم|يستخدم|سرق|خد|هز|خلص|سحب|كيهز|دار|دخل|شرا|ستعمل|معلومات)"
    r"|ولدي استعمل|استعمل كارت|استعمل بطاق|تخطفات|تخدات مني"
)

# Ambiguous phrases need a payment, withdrawal or statement context.
TRANSACTION = _r(
    r"payment|purchase|transaction|charge|withdraw|debit|statement|cash|money|paid|spent|spending|atm|bank machine|direct deposit"
    r"|فلوس|دفع|سحب|ديبيت|خصم|اقتطاع|عمليه|معامله|خلاص|بايمون|مبلغ|الرولفي|كشف|رسوم|خلص|ترونزاكسيون|طرونزاكسيون|تكاليف|ايداع"
)
DENIAL = _r(
    r"unusual|\bodd\b|weird|random|strange|unknown|unrecogni[sz]|unfamiliar|mysterious|suspicious|fishy|questionable"
    r"|(?:didn'?t|haven'?t|don'?t|wasn'?t|not|never) (?:recogni[sz]|recongi|make|made|authori[sz]|approve|do\b|create|done|sign|set up|agree|mine|my (?:transaction|payment|charge)|me |by me|recall|remember|complete|submit|purchase|used|use |charge|belong to me|take out|withdraw)"
    r"|(?:didn'?t|did not|wasn'?t me).{0,20}(?:do |make|made|withdraw|authori[sz]|approve|order|buy|use|set up|take out)"
    r"|but i (?:did not|didn'?t)\s*(?:[.!?]|$)|doesn'?t belong to me|not belong to me|isn'?t mine|don'?t think i made|not sure (?:if|whether) i|disagree with a charge"
    r"|(?:know|understand) where (?:this|the|that) (?:charge|payment|withdrawal)|know what this charge|where (?:this|the|that) (?:charge|transaction|payment|withdrawal) (?:came|is coming) from"
    r"|what is this (?:cash withdrawal|charge on my card)|not mine|ممتاكدش|معرفتش|ما هزيت|ماكانضنش|مشبوه|غريب|عشوائي|ماشي ديالي|مش ديالي|بلا ما نعرف|بلا ما نوافق"
    r"|ما ?(?:عارف|عرفت|كنعرف|كنتش متاكد|درت|عملت|وافقت|سمحت|اذنت|فكر|خديت|خدت|خرجت|خلصت|كنفهمش منين)"
    r"|مخديت|مكونفيرميتش|ممفكرش|ماشي انا|مجهول|متعرفتش|ما كانش من قبلي|نعتارض|نتنازع"
)
# The supplied taxonomy groups unrecognized direct debits under suspected fraud.
DEBIT = _r(r"direct debit|(?:ديبيت|خصم|دفع|سحب) (?:ال)?مباشر|دفعه (?:ال)?مباشره")
DISPUTE = _r(r"\bdispute\b|نزاع")
FEE = _r(r"\bfees?\b|double|twice|exchange rate|رسوم|مصاريف|جوج مرات")


DEBIT_INFO = _r(r"how (?:can|do) i (?:set up|create)|what is a direct debit")
PIN_SEARCH = _r(r"نلق.{0,8}(?:البين|كود|الرمز السري)")


def is_fraud(t: str) -> bool:
    """Check a normalized message for theft, misuse or an unrecognized transaction."""
    if SECURITY.search(t) or (LOSS.search(t) and not PIN_SEARCH.search(t)):
        return True
    if TRANSACTION.search(t) and DENIAL.search(t):
        return True
    if DEBIT.search(t) and not (DEBIT_INFO.search(t) or FEE.search(t)):
        return True
    return bool(DISPUTE.search(t) and TRANSACTION.search(t) and not FEE.search(t))


RULES = [
    # 1. card swallowed / stuck in ATM -> cards (must precede the fraud 'lost/stolen' rule)
    (
        "card_problem",
        _r(
            r"(atm|machine|cash point).{0,40}(swallow|stuck|ate |eaten|kept|keep|took|retain|won't give|wont give|not return|didn't return|did not return|give (it )?back)"
            r"|(card).{0,30}(swallow|stuck in|eaten|retained|lost in (the )?atm|in the atm)"
            r"|(الصراف|الالي|ماكينه|المكينه|الموزع).{0,40}(شد بطاق|بلع|كلا|كلات|بقات|حبس|خدا|اخذ|علق|بقا)"
        ),
        "strong",
    ),
    # 2. Bilingual fraud checks, after the ATM exception.
    ("suspected_fraud", is_fraud, "strong"),
    # 3. account access / identity / passcode / personal details
    (
        "account_access",
        _r(
            r"identity|identification|passcode|pass code|password|personal (details|information|data)|source of (my )?(funds|money)"
            r"|\bid\b|selfie|proof of|prove (who|it's me|my)|(close|delete|terminate|cancel) (my )?account|(change|update|edit|correct) (my )?(name|address|details|phone number|date of birth|email)"
            r"|verify (my )?(account|myself)|verification (of|for) (my )?account|(can't|cannot|unable to) access (my |the )?account|ما ?قدرتش ندخل للحساب|ماعقلتش علي الكود|can't (log|sign) in|cannot (log|sign) in|locked out"
            r"|هويت|الهويه|بطاقه التعريف|الكارط الوطنيه|رمز (المرور|الدخول|التطبيق)|كلمه (السر|المرور)|مصدر (الاموال|الفلوس|الدخل)|المعلومات الشخصيه|معلوماتي|بياناتي|عنواني|نغلق الحساب|اغلاق الحساب|حذف الحساب|نمسح الحساب|نسد الحساب|نحيد الحساب|سيلفي|اتحقق من حسابي|نأكد حسابي|نأكد هويتي|ما قادرش ندخل|معلومات حسابي"
        ),
        "strong",
    ),
    # 4. informational questions (other): limits, age, supported countries/currencies, visa/mastercard, exchange rate info
    (
        "other",
        _r(
            r"(top.?up|disposable|card|daily|monthly|spending|withdrawal) limits?|limits? (on|for|of)|age limit|how old|years old|under (18|eighteen)|\bage\b|child|kid|minor"
            r"|(which|what|any|supported|support) (countries|currencies|cards)|countries|fiat|(visa|mastercard)\b|supported|available in|in which (country|countries)|can i use (it|my card|the app) (in|abroad)"
            r"|(what|which|current|live) (is the )?exchange rates?|exchange rates? (do you|are you|is)|how (do|can) i exchange|exchange (money|currency|currencies)|atm.{0,20}(near|where|find|locat|support)|where.{0,20}atm"
            r"|الحد (الاقصى|الاعلى|ديال)|الحدود|حدود|السن|العمر|الاطفال|طفل|ولدي صغير|البلدان|الدول|بلدان|العملات|فيزا|ماستركارد|مدعوم|مدعومه|كيفاش نبدل (العمله|الفلوس)|سعر الصرف الحالي|كيفاش نصرف"
        ),
        "weak",
    ),
    # 5. fee disputes
    (
        "fee_dispute",
        _r(
            r"\bfees?\b|charged|charges?\b|overcharg|extra (money|amount|charge|fee)|additional (charge|fee)|refund|reimburs|money back"
            r"|twice|double|duplicate|same (transaction|payment)|multiple (of the same )?(transaction|payment)|commission|cost me|wrong (exchange )?rate|incorrect (exchange )?rate|(bad|different|worse) (exchange )?rate|exchange rate.{0,30}(wrong|incorrect|higher|different|bad)"
            r"|رسوم|رسم|ضريبه|تكاليف|تكلفه|عموله|زايده|زايد|اضافي|غالط|استرجاع|نسترجع|رد (لي )?الفلوس|تعويض|مرتين|جوج مرات|مضاعف|خلصت|اقتطعو|كيحسبو|سعر الصرف"
        ),
        "strong",
    ),
    # 6. transfers / top-ups / deposits / balance
    (
        "transfer_problem",
        _r(
            r"transfer|top.?up|\btopp?ed\b|deposit|cheque|check deposit|beneficiar|balance|salary|wire|\biban\b|\bsepa\b|send (money|funds)|sent (money|funds)|received|receiving|incoming|funds|pending payment|add(ed)? (money|funds)"
            r"|تحويل|تحول|نحول|حول|التعبئه|تعبئه|نعبي|نعبئ|نعبا|الشحن|شحن|نشحن|رصيد|ايداع|الايداع|شيك|مستفيد|راتب|حوالات|حواله|وصل|توصل|وصلات|وصلني|الفلوس ما|كريبتو|فلوسي"
        ),
        "strong",
    ),
    # 7. cards (everything else that mentions a card / PIN / ATM / withdrawal / payment)
    (
        "card_problem",
        _r(
            r"\bcard|\bpin\b|atm|cash withdrawal|withdraw|contactless|apple pay|google pay|virtual|physical|activate|disposable|expire|expiry|\bnfc\b|declined|payment (was|is|got)? ?(refused|declined|rejected|pending|reverted)|delivery|delivered|arrive"
            r"|بطاق|كارط|كارت|لكارط|البين|الرقم السري|الرمز السري|الصراف|الالي|ماكينه|المكينه|سحب|نسحب|بلا تلامس|كونتاكت|ابل باي|جوجل باي|افتراضي|الدفع|دفعه|خلاص|باي|تفعيل|نفعل|نطلب|توصيل"
        ),
        "strong",
    ),
]

# Match the specific issues in taxonomy.md before using the category default.
# A general question can describe a serious incident, so punctuation and
# question words alone never determine priority.
DOUBLE = _r(
    r"twice|double|duplicate|two times|more than once|same (transaction|payment).{0,25}(again|two)"
    r"|مرتين|جوج (دال|ديال )?مرات|زوج دالمرات|مضاعف|كثر من مره"
)
CASH_ERROR = _r(
    r"wrong amount|full amount|not enough cash|less (money|cash|than)|only (got|gave|received)|incorrect amount|short.?changed"
    r"|مبلغ.{0,10}(غالط|خاطئ|ناقص)|عطاني.{0,20}(قل|ناقص)"
)
PIN_LOCK = _r(r"block|locked|too many|attempts|tries|مبلوك|بلوك|محاولات|محظور|تسد|تحبس")
CARD_INFO = _r(
    r"apple pay|google pay|expir|spare|extra card|another card|second card|physical card|disposable"
    r"|delivery time|how (long|soon|fast)|when (will|can|should)|order|how (do|can) i get|where.{0,20}pin"
    r"|ابل باي|جوجل باي|غادا تسالي|تسالا|تنتهي|صلاحي|اضافي|ثانيه|ماديه|افتراضي|نطلب|وقتاش|شحال.{0,15}وقت"
)
CARD_ISSUE = _r(
    r"not working|doesn.t work|declin|activat|pending|link|not arrived|ما خدام|مخدام|تفعيل|رفض|معلق"
)
TRANSFER_FAIL = _r(
    r"fail|unsuccessful|didn.t (work|go through)|not (work|go through)|missing|hasn.t|haven.t"
    r"|never (arrived|received|got)|not (been )?(received|arrived|showing|updated|credited)|didn.t (arrive|receive|show|pop|get)|still (not|haven)|has not (come|changed)|still waiting|where (is|did)"
    r"|فشل|ما ?(وصل|توصل|بان|دخل|تبدل|دوز|بغاش)|ميدوزش|مازال|فين هو"
)
TOPUP = _r(r"top[ -]?up|topp?ing up|تعبئ|نشحن|نعبي|نعبئ")
TOPUP_REVERSED = _r(r"revert|revers|returned|gone|disappear|رجع|تلغات")
TRANSFER_INFO = _r(
    r"how (long|soon|fast)|how much time|time.{0,15}take|when will|automatic|auto.?top|شحال|وقتاش|تلقائي|اسرع"
)
ACCESS_LOST = _r(
    r"forgot|lost|can.t remember|cannot remember|reset|locked out|نسيت|ماعقلتش|ضيع"
)
IDENTITY_INFO = _r(r"why|do i (have|need) to|is it necessary|علاش|واش خاصني|واش ضروري")


IDENTITY = _r(r"identit|verify|هوي")
TOPUP_ISSUE = _r(r"pending|fail|verify|معلق|فشل|تاكيد")
PASSCODE = _r(r"pass ?code|password|كلمه السر|رمز المرور|ماعقلتش علي الكود")
ATM_CARD = _r(
    r"(atm|machine).{0,25}(kept|took|ate|retained) my card|بطاقه محاصره|بطاق.{0,15}من الصراف"
)
TRANSFER = _r(r"transfer|beneficiary|recipient|تحويل|الترونسفير|حولت")
CARD_ORDER = _r(
    r"(get|want|need|apply for|request).{0,18}(new |virtual |physical )?card|نحصل.{0,15}(كارط|بطاق)"
)


def urgency_for(t, category, rule):
    """Use only the normalized message and the predicted category."""
    if category == "suspected_fraud" or rule == 0:
        return "high"  # Fraud or an ATM retaining a card.
    if DOUBLE.search(t) or CASH_ERROR.search(t):
        return "high"
    if ATM_CARD.search(t) or PASSCODE.search(t):
        return "high"
    if TRANSFER.search(t) and TRANSFER_FAIL.search(t) and category != "fee_dispute":
        return "high"
    if TOPUP.search(t) and TOPUP_REVERSED.search(t):
        return "high"
    if category == "other":
        return "low" if rule is not None else "normal"
    if category == "fee_dispute":
        return "normal"
    if category == "account_access":
        if ACCESS_LOST.search(t):
            return "high"
        if IDENTITY_INFO.search(t) and IDENTITY.search(t):
            return "low"
    if category == "transfer_problem":
        if TOPUP.search(t):
            if TOPUP_ISSUE.search(t):
                return "normal"
            return "low"
        if TRANSFER_FAIL.search(t):
            return "high"
        if TRANSFER_INFO.search(t):
            return "low"
    if category == "card_problem":
        if PIN_LOCK.search(t):
            return "high"
        if (CARD_INFO.search(t) or CARD_ORDER.search(t)) and not CARD_ISSUE.search(t):
            return "low"
    return "normal"


def classify(text: str):
    """Return category, urgency, rule index and strength."""
    t = " ".join(normalize(text).split())
    for i, (category, pattern, strength) in enumerate(RULES):
        matched = pattern(t) if callable(pattern) else pattern.search(t)
        if matched:
            return category, urgency_for(t, category, i), i, strength
    return "other", urgency_for(t, "other", None), None, "none"


def predict(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _id, text in zip(df["id"], df["text"]):
        cat, urg, rule, strength = classify(text)
        conf = {"none": 0.2, "weak": 0.5, "strong": 0.7}[strength]
        rows.append(
            {
                "id": _id,
                "category": cat,
                "urgency": urg,
                "team": TEAM[cat],
                "confidence": conf,
                "needs_human": conf < 0.5,
                "rule": rule,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- metrics
def macro_f1(y_true, y_pred, labels=CATEGORIES):
    f1s = {}
    for c in labels:
        tp = sum((a == c and b == c) for a, b in zip(y_true, y_pred))
        fp = sum((a != c and b == c) for a, b in zip(y_true, y_pred))
        fn = sum((a == c and b != c) for a, b in zip(y_true, y_pred))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s[c] = 2 * p * r / (p + r) if p + r else 0.0
    return sum(f1s.values()) / len(labels), f1s


def report(df: pd.DataFrame, pred: pd.DataFrame) -> tuple:
    m = df.merge(pred, on="id", suffixes=("", "_pred"))
    out = {"n": len(m)}
    for name, sub in [
        ("all", m),
        ("en", m[m.lang == "en"]),
        ("darija", m[m.lang == "darija"]),
    ]:
        mf1, f1s = macro_f1(sub.category.tolist(), sub.category_pred.tolist())
        fraud = sub[sub.category == "suspected_fraud"]
        # Count missed fraud and false alarms separately.
        predicted_fraud = sub.category_pred == "suspected_fraud"
        actual_fraud = sub.category == "suspected_fraud"
        hits = int((predicted_fraud & actual_fraud).sum())
        out[name] = {
            "fraud_detected": hits,
            "fraud_missed": int(actual_fraud.sum()) - hits,
            "fraud_false_alarms": int(predicted_fraud.sum()) - hits,
            "fraud_precision": round(hits / max(1, int(predicted_fraud.sum())), 3),
            "n": len(sub),
            "accuracy": round((sub.category == sub.category_pred).mean(), 3),
            "macro_f1": round(mf1, 3),
            "f1_per_category": {k: round(v, 3) for k, v in f1s.items()},
            "recall_per_category": {
                c: float(round((sub[sub.category == c].category_pred == c).mean(), 3))
                for c in CATEGORIES
            },
            "fraud_recall": round((fraud.category_pred == "suspected_fraud").mean(), 3),
            "fraud_recall_high_urgency": round(
                (
                    (fraud.category_pred == "suspected_fraud")
                    & (fraud.urgency_pred == "high")
                ).mean(),
                3,
            ),
            "urgency_accuracy": round((sub.urgency == sub.urgency_pred).mean(), 3),
            "team_accuracy": round((sub.team == sub.team_pred).mean(), 3),
            "share_sent_to_human": round(sub.needs_human.mean(), 3),
        }
    out["confusion_true_rows_pred_cols"] = (
        pd.crosstab(m.category, m.category_pred)
        .reindex(index=CATEGORIES, columns=CATEGORIES, fill_value=0)
        .T.to_dict()
    )
    return out, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "train"])
    ap.add_argument(
        "--errors", type=int, default=0, help="print N misclassified messages"
    )
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.read_json(Path("data") / f"{a.split}.jsonl", lines=True)
    rep, merged = report(df, predict(df))
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / f"baseline_keywords_{a.split}.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf8"
    )
    for k in ("all", "en", "darija"):
        r = rep[k]
        print(
            f"[{a.split}/{k:6}] n={r['n']:4} acc={r['accuracy']:.3f} macroF1={r['macro_f1']:.3f} "
            f"fraud_recall={r['fraud_recall']:.3f} urgency_acc={r['urgency_accuracy']:.3f} to_human={r['share_sent_to_human']:.3f}"
        )
        print(
            f"   fraud: {r['fraud_detected']} detected, {r['fraud_missed']} missed, "
            f"{r['fraud_false_alarms']} false alarms, precision={r['fraud_precision']:.3f}"
        )
        print("   recall/category:", r["recall_per_category"])
    if a.errors:
        err = merged[merged.category != merged.category_pred].sample(
            min(a.errors, (merged.category != merged.category_pred).sum()),
            random_state=0,
        )
        for _, e in err.iterrows():
            print(
                f"{e.lang:6} true={e.category:16} pred={e.category_pred:16} | {e.text[:110]}"
            )
