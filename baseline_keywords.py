"""Checkpoint 3 - keyword-rules baseline for the NoorPay complaint triage.

Rules are ordered (first match wins) and were written by reading train.jsonl only.
dev.jsonl is never used to write rules: it is only used to measure.

Usage:
    python baseline_keywords.py                 # measures on dev.jsonl
    python baseline_keywords.py --split train   # sanity check on the data used to write the rules
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

CATEGORIES = ["transfer_problem", "card_problem", "fee_dispute",
              "account_access", "suspected_fraud", "other"]
TEAM = {"transfer_problem": "payments", "card_problem": "cards", "fee_dispute": "billing",
        "account_access": "accounts", "suspected_fraud": "fraud", "other": "general"}


# --------------------------------------------------------------------------- text
def normalize(text: str) -> str:
    """Lowercase, remove Arabic diacritics/tatweel, unify alef/yaa/taa-marbuta."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)          # diacritics + tatweel
    t = re.sub(r"[\u0623\u0625\u0622]", "\u0627", t)      # alef variants -> alef
    t = t.replace("\u0649", "\u064A").replace("\u0629", "\u0647")  # alef maqsura, taa marbuta
    t = t.replace("\u2019", "'")
    return t


def _r(pattern: str) -> re.Pattern:
    return re.compile(normalize(pattern))


# --------------------------------------------------------------------------- rules
# Each rule = (category, regex, strength). Order matters: first match wins.
# strength is used for the baseline confidence: "strong" = very specific cue.
CARD_NOUN_AR = r"(بطاق|كارط|كارت|هاتف|تليفون|تلفون|فون|بزطام|محفظ|حقيب|ساك)"
LOST_AR = r"(سرق|تسرق|ضاع|ضيع|ضايع|مفقود|مشي|تسراق)"

RULES = [
    # 1. card swallowed / stuck in ATM -> cards (must precede the fraud 'lost/stolen' rule)
    ("card_problem", _r(r"(atm|machine|cash point).{0,40}(swallow|stuck|ate |eaten|kept|keep|took|retain|won't give|wont give|not return|didn't return|did not return|give (it )?back)"
                        r"|(card).{0,30}(swallow|stuck in|eaten|retained|lost in (the )?atm|in the atm)"
                        r"|(الصراف|الالي|ماكينه|المكينه|الموزع).{0,40}(بلع|كلا|كلات|بقات|حبس|خدا|اخذ|علق|بقا)"), "strong"),
    # 2. suspected fraud: lost/stolen, unrecognised, unauthorised, compromised
    ("suspected_fraud", _r(r"stolen|stole\b|theft|thief|fraud|scam|hack|compromis|unauthori[sz]ed|skimm|clone|copy of my card"
                          r"|lost (my |the )?(card|phone|wallet|cards)|(card|phone|wallet) (is |was |has been |got )?(lost|gone|missing)"
                          r"|(don't|dont|do not|didn't|didnt|did not|never|not|haven't|havent|wasn't) (recogni[sz]e|make|made|authori[sz]e|approve|do this|sign|set up|agree)"
                          r"|(not|n't) (mine|me who)|unknown (payment|transaction|charge|withdrawal)|strange (payment|transaction|charge)"
                          r"|someone (else |is |has |may |might |just )*(use|used|using|made|took|take|withdr|access|got|has)"
                          r"|direct debit|freeze|block my (card|account)|misplaced|can't find my (card|phone)|cannot find my (card|phone)|money (is )?(missing|gone)"
                          r"|identity (was )?stolen|phone is gone|dispute|no longer have my (phone|card)|without my (knowledge|permission|consent)|made by someone|somebody|someone"
                          r"|(can't|cannot|don't|dont|do not|didn't|did not) (recall|remember|know|understand where)|(didn't|did not|not me|wasn't me|was not me).{0,25}(do|make|made|withdraw|authori[sz]e|approve|order|buy|use|set|get)|unrecogni[sz]|unfamiliar|mysterious|gone missing|where (this|the|that) (charge|transaction|payment|withdrawal) came from|not sure (if )?(i|this|it)"

                          r"|" + LOST_AR + r".{0,40}" + CARD_NOUN_AR + r"|" + CARD_NOUN_AR + r".{0,40}" + LOST_AR +
                          r"|احتيال|نصب|اختراق|مخترق|جمد|تجميد|غير مصرح|بلا اذن|بلا علمي|ماعرفتش|ما عرفتش|ماعرفتهاش|ما عرفتهاش|مادرتش|ما درتش|ما خديتش|ماخديتش|ماخدتهمش|ما خدتهمش|ماكنتش متاكد|ما وافقتش|ماوافقتش|ما سمحتش|ما اذنتش"
                          r"|ما ?درتهاش|ما ?درتوش|ما ?كنعرفش|ماكنعرفش|متعرفتش|مامفكراش|ما ?فكراش|ماعندهاش|مجهول|غريبه|دفعه خاطئه|ماشي انا|تخدات مني|تخطفات|شي (حد|واحد)|ولدي استعمل|استعمل كارت|استعمل بطاق|استعملو|تستعمل"
                          r"|شي واحد (اخر|آخر)? ?(كا|ك)?(يستعمل|استعمل|استخدم|يستخدم|سرق|خد|هز|كايهز|دار|كيهز)|ديبيت مباشر|خصم مباشر|اقتطاع"), "strong"),
    # 3. account access / identity / passcode / personal details
    ("account_access", _r(r"identity|identification|passcode|pass code|password|personal (details|information|data)|source of (my )?(funds|money)"
                          r"|\bid\b|selfie|proof of|prove (who|it's me|my)|(close|delete|terminate|cancel) (my )?account|(change|update|edit|correct) (my )?(name|address|details|phone number|date of birth|email)"
                          r"|verify (my )?(account|myself)|verification (of|for) (my )?account|can't (log|sign) in|cannot (log|sign) in|locked out"
                          r"|هويت|الهويه|بطاقه التعريف|الكارط الوطنيه|رمز (المرور|الدخول|التطبيق)|كلمه (السر|المرور)|مصدر (الاموال|الفلوس|الدخل)|المعلومات الشخصيه|معلوماتي|بياناتي|عنواني|نغلق الحساب|اغلاق الحساب|حذف الحساب|نمسح الحساب|نسد الحساب|نحيد الحساب|سيلفي|اتحقق من حسابي|نأكد حسابي|نأكد هويتي|ما قادرش ندخل|معلومات حسابي"), "strong"),
    # 4. informational questions (other): limits, age, supported countries/currencies, visa/mastercard, exchange rate info
    ("other", _r(r"(top.?up|disposable|card|daily|monthly|spending|withdrawal) limits?|limits? (on|for|of)|age limit|how old|years old|under (18|eighteen)|\bage\b|child|kid|minor"
                 r"|(which|what|any|supported|support) (countries|currencies|cards)|countries|fiat|(visa|mastercard)\b|supported|available in|in which (country|countries)|can i use (it|my card|the app) (in|abroad)"
                 r"|(what|which|current|live) (is the )?exchange rates?|exchange rates? (do you|are you|is)|how (do|can) i exchange|exchange (money|currency|currencies)|atm.{0,20}(near|where|find|locat|support)|where.{0,20}atm"
                 r"|الحد (الاقصى|الاعلى|ديال)|الحدود|حدود|السن|العمر|الاطفال|طفل|ولدي صغير|البلدان|الدول|بلدان|العملات|فيزا|ماستركارد|مدعوم|مدعومه|كيفاش نبدل (العمله|الفلوس)|سعر الصرف الحالي|كيفاش نصرف"), "weak"),
    # 5. fee disputes
    ("fee_dispute", _r(r"\bfees?\b|charged|charges?\b|overcharg|extra (money|amount|charge|fee)|additional (charge|fee)|refund|reimburs|money back"
                       r"|twice|double|duplicate|same (transaction|payment)|multiple (of the same )?(transaction|payment)|commission|cost me|wrong (exchange )?rate|incorrect (exchange )?rate|(bad|different|worse) (exchange )?rate|exchange rate.{0,30}(wrong|incorrect|higher|different|bad)"
                       r"|رسوم|رسم|ضريبه|تكاليف|تكلفه|عموله|زايده|زايد|اضافي|غالط|استرجاع|نسترجع|رد (لي )?الفلوس|تعويض|مرتين|جوج مرات|مضاعف|خلصت|اقتطعو|كيحسبو|سعر الصرف"), "strong"),
    # 6. transfers / top-ups / deposits / balance
    ("transfer_problem", _r(r"transfer|top.?up|topp?ed|deposit|cheque|check deposit|beneficiar|balance|salary|wire|\biban\b|\bsepa\b|send (money|funds)|sent (money|funds)|received|receiving|incoming|funds|pending payment|add(ed)? (money|funds)"
                            r"|تحويل|تحول|نحول|حول|التعبئه|تعبئه|نعبي|نعبئ|نعبا|الشحن|شحن|نشحن|رصيد|ايداع|الايداع|شيك|مستفيد|راتب|حوالات|حواله|وصل|توصل|وصلات|وصلني|الفلوس ما|كريبتو|فلوسي"), "strong"),
    # 7. cards (everything else that mentions a card / PIN / ATM / withdrawal / payment)
    ("card_problem", _r(r"\bcard|\bpin\b|atm|cash withdrawal|withdraw|contactless|apple pay|google pay|virtual|physical|activate|disposable|expire|expiry|\bnfc\b|declined|payment (was|is|got)? ?(refused|declined|rejected|pending|reverted)|delivery|delivered|arrive"
                       r"|بطاق|كارط|كارت|لكارط|البين|الرقم السري|الرمز السري|الصراف|الالي|ماكينه|المكينه|سحب|نسحب|بلا تلامس|كونتاكت|ابل باي|جوجل باي|افتراضي|الدفع|دفعه|خلاص|باي|تفعيل|نفعل|نطلب|توصيل"), "strong"),
]

URGENT_HIGH_EN = _r(r"blocked|stuck|swallow|failed|fail\b|didn't arrive|not arrive|hasn't arrived|not received|haven't received|missing|twice|forgot|forgotten|wrong amount|only (got|gave)|reverted|not updated|not showing|urgent|asap|now\b|help!|lost|stolen|declined|disappeared|gone")
URGENT_HIGH_AR = _r(r"مبلوك|بلوك|علق|بقات|فشل|فشلات|ما وصلش|ما وصلاتش|ما توصلتش|ناقص|نقص|جوج مرات|مرتين|نسيت|ضاع|رجع|رجعات|ما بانش|ما بانتش|مستعجل|بسرعة|دابا|رفض|ترفض|اختفى|اختفات")
URGENT_LOW = _r(r"^(how (do|can|long|to)|what (is|are|do|can)|where (can|do|is)|can i|could i|do you|is there|are there|which|i want to|i would like|i'd like|i need to (order|get|activate))"
                r"|^(كيفاش|اشنو|شنو|فين|واش|بغيت|شحال|علاش|واش يمكن)")


def classify(text: str):
    """Return (category, urgency, matched_rule_index or None)."""
    t = normalize(text)
    for i, (cat, rx, _) in enumerate(RULES):
        if rx.search(t):
            break
    else:
        return "other", "normal", None, "none"
    cat, strength = RULES[i][0], RULES[i][2]
    if cat == "suspected_fraud":
        urg = "high"                              # rule R2
    elif cat == "other":
        urg = "low"
    elif URGENT_HIGH_EN.search(t) or URGENT_HIGH_AR.search(t):
        urg = "high"
    elif URGENT_LOW.search(t):
        urg = "low"
    else:
        urg = "normal"
    return cat, urg, i, strength


def predict(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _id, text in zip(df["id"], df["text"]):
        cat, urg, rule, strength = classify(text)
        conf = {"none": 0.2, "weak": 0.5, "strong": 0.7}[strength]
        rows.append({"id": _id, "category": cat, "urgency": urg, "team": TEAM[cat],
                     "confidence": conf, "needs_human": conf < 0.5, "rule": rule})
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


def report(df: pd.DataFrame, pred: pd.DataFrame) -> dict:
    m = df.merge(pred, on="id", suffixes=("", "_pred"))
    out = {"n": len(m)}
    for name, sub in [("all", m), ("en", m[m.lang == "en"]), ("darija", m[m.lang == "darija"])]:
        mf1, f1s = macro_f1(sub.category.tolist(), sub.category_pred.tolist())
        fraud = sub[sub.category == "suspected_fraud"]
        out[name] = {
            "n": len(sub),
            "accuracy": round((sub.category == sub.category_pred).mean(), 3),
            "macro_f1": round(mf1, 3),
            "f1_per_category": {k: round(v, 3) for k, v in f1s.items()},
            "recall_per_category": {c: float(round((sub[sub.category == c].category_pred == c).mean(), 3)) for c in CATEGORIES},
            "fraud_recall": round((fraud.category_pred == "suspected_fraud").mean(), 3),
            "fraud_recall_high_urgency": round(((fraud.category_pred == "suspected_fraud") & (fraud.urgency_pred == "high")).mean(), 3),
            "urgency_accuracy": round((sub.urgency == sub.urgency_pred).mean(), 3),
            "team_accuracy": round((sub.team == sub.team_pred).mean(), 3),
            "share_sent_to_human": round(sub.needs_human.mean(), 3),
        }
    out["confusion_true_rows_pred_cols"] = pd.crosstab(m.category, m.category_pred).reindex(index=CATEGORIES, columns=CATEGORIES, fill_value=0).T.to_dict()
    return out, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "train"])
    ap.add_argument("--errors", type=int, default=0, help="print N misclassified messages")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.read_json(Path("data") / f"{a.split}.jsonl", lines=True)
    rep, merged = report(df, predict(df))
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / f"baseline_keywords_{a.split}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf8")
    for k in ("all", "en", "darija"):
        r = rep[k]
        print(f"[{a.split}/{k:6}] n={r['n']:4} acc={r['accuracy']:.3f} macroF1={r['macro_f1']:.3f} "
              f"fraud_recall={r['fraud_recall']:.3f} urgency_acc={r['urgency_accuracy']:.3f} to_human={r['share_sent_to_human']:.3f}")
        print("   recall/category:", r["recall_per_category"])
    if a.errors:
        err = merged[merged.category != merged.category_pred].sample(min(a.errors, (merged.category != merged.category_pred).sum()), random_state=0)
        for _, e in err.iterrows():
            print(f"{e.lang:6} true={e.category:16} pred={e.category_pred:16} | {e.text[:110]}")