from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import shap


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

PRIMARY_NAVY = "#1E3A8A"
SLATE_DARK = "#0F172A"
SLATE_MUTED = "#475569"
BORDER_LIGHT = "#E2E8F0"
RISK_HIGH = "#B91C1C"
RISK_AMBER = "#B45309"
RISK_LOW = "#0F766E"


st.set_page_config(
    page_title="Credit Default Decision Support",
    layout="wide",
    initial_sidebar_state="expanded",
)


TEXTS = {
    "en": {
        "page_title": "Credit Default Decision Support",
        "subtitle": "Explainable Credit Default Risk Prediction — Application-Time Loan Risk Review Workspace",
        "gov_title": "Decision-Support Notice:",
        "gov_body": (
            "This system estimates application-time default probability to assist human underwriting review. "
            "It does not issue automated lending approvals or rejections. Reviewers must inspect individual "
            "reason codes alongside complete applicant documentation before any lending decision."
        ),
        "sidebar_lang": "Interface Language",
        "sidebar_controls": "Review Controls",
        "sample_label": "Load Sample Applicant",
        "sample_help": "Loads an anonymized holdout applicant profile. Any input field can be modified afterward.",
        "threshold_header": "Decision-Review Threshold",
        "threshold_label": "Flag for Enhanced Review at or above",
        "threshold_help": "Applicants whose calibrated default probability meets or exceeds this cutoff are routed to Enhanced Review.",
        "btn_max_f1": "Max-F1 Cutoff",
        "btn_high_rec": "High-Recall Cutoff",
        "provenance_header": "Model Provenance",
        "tab_review": "Loan Risk Review",
        "tab_model": "Model Card & Fairness Audit",
        "subtab_inputs": "Applicant Application-Time Profile",
        "subtab_shap": "Individual Reason Codes (Local SHAP)",
        "subtab_holdout": "Holdout Performance & Thresholds",
        "subtab_global": "Global Risk Drivers (Top 15 SHAP)",
        "subtab_fairness": "Subgroup Performance & Fairness Audit",
        "risk_summary_header": "Risk Assessment Output",
        "prob_calibrated": "Calibrated Default Probability",
        "prob_score": "Estimated Default Risk Score",
        "prob_note": "Base default rate: 8.07% | Calibration ECE: 0.00091",
        "queue_label": "Review Queue Recommendation",
        "queue_high": "Enhanced Review",
        "queue_low": "Standard Review",
        "vs_cutoff": "vs. review threshold",
        "ratios_label": "Credit Term / Loan-to-Goods",
        "ratios_note": "Annuity-to-credit and loan-to-goods ratios",
        "ext_mean_label": "External Score Mean",
        "ext_missing_note": "of 3 bureau scores unavailable",
        "unavailable": "Unavailable",
        "inputs_caption": (
            "Edit any application-time financial, demographic, or external bureau field. Secondary application "
            "attributes default to training-set medians and modes to preserve exact pipeline schema alignment."
        ),
        "sec_financial": "Financial Terms",
        "sec_profile": "Applicant Profile",
        "sec_external": "External Credit Bureau Scores",
        "f_income": "Annual Income",
        "f_income_help": "Total reported annual income at application time.",
        "f_credit": "Total Loan Amount",
        "f_credit_help": "Requested principal credit amount.",
        "f_annuity": "Scheduled Loan Annuity",
        "f_annuity_help": "Periodic loan installment payment; used to compute Credit Term (Annuity / Credit).",
        "f_goods": "Financed Goods Price",
        "f_goods_help": "Market price of the goods financed; used to compute Loan-to-Goods Ratio.",
        "f_contract": "Contract Type",
        "f_age": "Applicant Age (Years)",
        "f_emp_anom": "Pensioner / Non-Standard Employment",
        "f_emp_anom_help": "Flags applicants without standard employment tenure (mirrors DAYS_EMPLOYED sentinel).",
        "f_emp_years": "Employment Tenure (Years)",
        "f_fam": "Household Size",
        "f_children": "Children",
        "f_gender": "Gender (Tracked for Audit)",
        "f_income_type": "Income Type",
        "f_education": "Education Level",
        "f_family": "Family Status",
        "f_ext1_miss": "EXT_SOURCE_1 Unavailable",
        "f_ext2_miss": "EXT_SOURCE_2 Unavailable",
        "f_ext3_miss": "EXT_SOURCE_3 Unavailable",
        "f_ext1": "EXT_SOURCE_1 (0.00 - 1.00)",
        "f_ext2": "EXT_SOURCE_2 (0.00 - 1.00)",
        "f_ext3": "EXT_SOURCE_3 (0.00 - 1.00)",
        "ext_help": "Normalized external credit bureau score (higher values generally correspond to lower default risk).",
        "shap_caption": (
            "Exact TreeSHAP attributions for the current applicant. Positive values (Red) push risk upward; "
            "negative values (Teal) reduce estimated risk relative to the population baseline."
        ),
        "shap_logodds_note": (
            "Note on Scale: SHAP values represent additive contributions in Log-Odds space, not direct percentage-point "
            "changes in probability."
        ),
        "risk_up_title": "Top Risk-Increasing Factors (+)",
        "risk_down_title": "Top Risk-Decreasing Factors (-)",
        "col_factor": "Factor Name",
        "col_value": "Input Value",
        "col_impact": "SHAP Impact (Log-Odds)",
        "holdout_header": "Untouched Holdout Test Performance",
        "m_roc": "Test ROC-AUC",
        "m_roc_help": "Ranking discrimination across all thresholds (0.50 = random, 1.00 = perfect).",
        "m_pr": "Test PR-AUC",
        "m_pr_help": "Precision-Recall area under curve; sensitive to minority default class (base rate 0.0807).",
        "m_brier": "Brier Score",
        "m_brier_help": "Mean squared error of predicted probabilities (lower is better).",
        "m_ece": "Calibration ECE",
        "m_ece_help": "Expected Calibration Error across 10 quantile bins; < 0.02 confirms well-calibrated probabilities.",
        "m_samples": "Test Samples",
        "m_samples_help": "Untouched 20% stratified holdout applicants evaluated once.",
        "op_table_title": "Operating Threshold Trade-Offs (OOF-Selected Cutoffs Evaluated Once on Holdout)",
        "global_shap_header": "Global Risk Drivers — Top 15 Mean |SHAP|",
        "global_shap_caption": (
            "Average absolute TreeSHAP contribution across a stratified 2,000-applicant holdout sample "
            "(measured in Log-Odds magnitude)."
        ),
        "fairness_header": "Subgroup Performance & Fairness Audit",
        "fairness_caption": (
            "Audited on the untouched holdout set at the 0.160 Max-F1 threshold. Ranking discrimination (ROC-AUC) "
            "is relatively consistent across groups, while review flag rates and False Positive Rates differ across "
            "gender and age brackets."
        ),
        "fairness_nuance": (
            "Methodological Note: No single metric conclusively establishes fairness or unfair bias on its own. "
            "Differences in flag rates and FPRs can reflect both underlying base-rate variation and feature proxies, "
            "highlighting areas that warrant structured human review and periodic governance auditing."
        ),
        "subgroup_select": "Select Subgroup Dimension",
        "parity_title": "Subgroup Disparity Summary (Max - Min Across Subgroups)",
        "err_income": "Annual income must be greater than zero.",
        "err_credit": "Total loan amount must be greater than zero.",
        "err_annuity": "Scheduled loan annuity must be greater than zero.",
        "err_goods": "Financed goods price must be greater than zero.",
        "err_annuity_gt_credit": "Scheduled annuity cannot exceed the total loan amount.",
        "err_age": "Applicant age must be between 18 and 100 years.",
        "err_emp_neg": "Employment tenure cannot be negative.",
        "err_emp_age": "Employment tenure exceeds plausible working years for the entered age.",
        "err_fam": "Household size must be at least 1.",
        "err_children": "Number of children must be less than total household size.",
        "preset_low": "Low-Risk Applicant (Sample)",
        "preset_mid": "Borderline / Moderate-Risk Applicant (Sample)",
        "preset_high": "High-Risk Applicant (Sample)",
    },
    "ar": {
        "page_title": "نظام دعم قرار مخاطر التعثر الائتماني",
        "subtitle": "التنبؤ القابل للتفسير بمخاطر التعثر — لوحة مراجعة مخاطر القروض وقت التقديم",
        "gov_title": "تنبيه حوكمة ودعم القرار:",
        "gov_body": (
            "يقدّر هذا النظام احتمالية التعثر وقت التقديم لدعم المراجعة البشرية فقط، ولا يتخذ قرار قبول أو رفض "
            "آلي للقروض. يجب على مراجع المخاطر فحص أكواد الأسباب الفردية مع كامل مستندات المتقدم قبل أي قرار."
        ),
        "sidebar_lang": "لغة الواجهة",
        "sidebar_controls": "أدوات المراجعة",
        "sample_label": "تحميل حالة نموذجية",
        "sample_help": "يحمّل ملف متقدم حقيقي مجهول الهوية من بيانات الاختبار، مع إمكانية تعديل أي حقل بعد التحميل.",
        "threshold_header": "عتبة المراجعة (Threshold)",
        "threshold_label": "تحويل للمراجعة المكثفة عند أو أعلى من",
        "threshold_help": "يُحوَّل المتقدم إلى المراجعة المكثفة إذا كانت احتمالية التعثر المعايرة تساوي هذه العتبة أو تفوقها.",
        "btn_max_f1": "عتبة Max-F1",
        "btn_high_rec": "عتبة High-Recall",
        "provenance_header": "بيانات النموذج",
        "tab_review": "مراجعة مخاطر القرض",
        "tab_model": "بطاقة النموذج وعدالة الفئات",
        "subtab_inputs": "بيانات المتقدم وقت التقديم",
        "subtab_shap": "أكواد الأسباب الفردية (Local SHAP)",
        "subtab_holdout": "أداء الاختبار وعتبات التشغيل",
        "subtab_global": "أبرز العوامل العالمية (Top 15 SHAP)",
        "subtab_fairness": "أداء الفئات الفرعية وفحص العدالة",
        "risk_summary_header": "ملخص تقييم المخاطر",
        "prob_calibrated": "احتمالية التعثر المعايرة",
        "prob_score": "درجة مخاطرة التعثر المقدرة",
        "prob_note": "معدل التعثر الأساسي: 8.07% | خطأ المعايرة ECE: 0.00091",
        "queue_label": "توصية مسار المراجعة",
        "queue_high": "مراجعة مكثفة (Enhanced Review)",
        "queue_low": "مراجعة اعتيادية (Standard Review)",
        "vs_cutoff": "مقارنة بعتبة المراجعة",
        "ratios_label": "معدل القسط / القرض للسلعة",
        "ratios_note": "نسب ائتمانية مهندسة من بيانات التقديم",
        "ext_mean_label": "متوسط التقييم الخارجي",
        "ext_missing_note": "من 3 تقييمات خارجية غير متوفرة",
        "unavailable": "غير متوفر",
        "inputs_caption": (
            "عدّل أي حقل مالي أو ديموغرافي أو تقييم ائتماني خارجي. تُستكمل الحقول الثانوية تلقائيًا "
            "من القيم الوسطية لبيانات التدريب للحفاظ على تطابق هيكل النموذج بالكامل."
        ),
        "sec_financial": "الشروط المالية",
        "sec_profile": "ملف المتقدم",
        "sec_external": "التقييمات الائتمانية الخارجية",
        "f_income": "الدخل السنوي",
        "f_income_help": "إجمالي الدخل السنوي المبلغ عنه وقت التقديم.",
        "f_credit": "إجمالي مبلغ القرض",
        "f_credit_help": "قيمة التمويل الإجمالية المطلوبة.",
        "f_annuity": "القسط الدوري المجدول",
        "f_annuity_help": "قيمة القسط الدوري؛ يُستخدم لحساب Credit Term (القسط / القرض).",
        "f_goods": "سعر السلعة الممولة",
        "f_goods_help": "القيمة السوقية للسلعة؛ يُستخدم لحساب نسبة القرض إلى سعر السلعة.",
        "f_contract": "نوع العقد",
        "f_age": "عمر المتقدم (بالسنوات)",
        "f_emp_anom": "متقاعد / توظيف غير تقليدي",
        "f_emp_anom_help": "يحدد المتقدمين بدون مدة توظيف قياسية (مؤشر DAYS_EMPLOYED).",
        "f_emp_years": "مدة التوظيف (بالسنوات)",
        "f_fam": "عدد أفراد الأسرة",
        "f_children": "عدد الأطفال",
        "f_gender": "النوع (لأغراض فحص العدالة)",
        "f_income_type": "مصدر الدخل",
        "f_education": "المستوى التعليمي",
        "f_family": "الحالة الاجتماعية",
        "f_ext1_miss": "تقييم EXT_SOURCE_1 غير متوفر",
        "f_ext2_miss": "تقييم EXT_SOURCE_2 غير متوفر",
        "f_ext3_miss": "تقييم EXT_SOURCE_3 غير متوفر",
        "f_ext1": "تقييم EXT_SOURCE_1 (0.00 - 1.00)",
        "f_ext2": "تقييم EXT_SOURCE_2 (0.00 - 1.00)",
        "f_ext3": "تقييم EXT_SOURCE_3 (0.00 - 1.00)",
        "ext_help": "درجة تقييم خارجية معيارية (القيم الأعلى ترتبط عادةً بمخاطرة تعثر أقل).",
        "shap_caption": (
            "تحليل TreeSHAP الدقيق للمتقدم الحالي. القيم الموجبة (الأحمر) ترفع المخاطرة، "
            "والقيم السالبة (الفيروزي) تخفضها مقارنة بمتوسط مجتمع المتقدمين."
        ),
        "shap_logodds_note": (
            "ملاحظة منهجية: تمثل قيم SHAP مساهمات جمعية في فضاء Log-Odds وليست تغيرات مباشرة في النسبة المئوية للاحتمال."
        ),
        "risk_up_title": "أبرز العوامل الرافعة للمخاطرة (+)",
        "risk_down_title": "أبرز العوامل الخافضة للمخاطرة (-)",
        "col_factor": "العامل المؤثر",
        "col_value": "القيمة المدخلة",
        "col_impact": "أثر SHAP (Log-Odds)",
        "holdout_header": "أداء الاختبار النهائي غير الملموس",
        "m_roc": "مقياس ROC-AUC",
        "m_roc_help": "قدرة النموذج على التمييز والترتيب عبر جميع العتبات.",
        "m_pr": "مقياس PR-AUC",
        "m_pr_help": "المساحة تحت منحنى الدقة والاستدعاء للفئة الأقل تمثيلًا (التعثر).",
        "m_brier": "مقياس Brier Score",
        "m_brier_help": "متوسط مربع خطأ الاحتمالات المتوقعة (القيمة الأقل أفضل).",
        "m_ece": "خطأ المعايرة ECE",
        "m_ece_help": "متوسط خطأ المعايرة عبر 10 شرائح كمية؛ أقل من 0.02 يؤكد جودة المعايرة.",
        "m_samples": "عينات الاختبار",
        "m_samples_help": "عدد المتقدمين في مجموعة الاختبار غير الملموسة (20%).",
        "op_table_title": "مقارنة عتبات التشغيل (مختارة من التدريب ومقيمة مرة واحدة على الاختبار)",
        "global_shap_header": "أبرز العوامل المؤثرة عالميًا — Top 15 Mean |SHAP|",
        "global_shap_caption": (
            "متوسط القيمة المطلقة لمساهمات TreeSHAP عبر عينة طبقية من 2,000 متقدم من بيانات الاختبار (بوحدة Log-Odds)."
        ),
        "fairness_header": "أداء الفئات الفرعية وفحص العدالة",
        "fairness_caption": (
            "تم الفحص على بيانات الاختبار عند عتبة Max-F1 (0.160). دقة الترتيب (ROC-AUC) متقاربة نسبيًا "
            "بين الفئات، بينما تختلف نسب التحويل للمراجعة ومعدل الإنذار الخاطئ (FPR) عبر النوع والفئات العمرية."
        ),
        "fairness_nuance": (
            "ملاحظة منهجية: لا يكفي مؤشر واحد بمفرده للجزم بوجود تحيز أو عدالة كاملة؛ فالفروقات في نسب المراجعة "
            "وFPR قد تعكس اختلاف معدلات التعثر الأساسية أو ارتباطات المتغيرات، مما يستدعي المراجعة البشرية والتدقيق الدوري."
        ),
        "subgroup_select": "اختر بُعد الفئة الفرعية",
        "parity_title": "ملخص الفروقات بين الفئات (الأعلى ناقص الأقل)",
        "err_income": "يجب أن يكون الدخل السنوي أكبر من صفر.",
        "err_credit": "يجب أن يكون إجمالي مبلغ القرض أكبر من صفر.",
        "err_annuity": "يجب أن يكون القسط الدوري أكبر من صفر.",
        "err_goods": "يجب أن يكون سعر السلعة الممولة أكبر من صفر.",
        "err_annuity_gt_credit": "لا يمكن أن يتجاوز القسط الدوري إجمالي مبلغ القرض.",
        "err_age": "يجب أن يكون عمر المتقدم بين 18 و100 سنة.",
        "err_emp_neg": "لا يمكن أن تكون مدة التوظيف قيمة سالبة.",
        "err_emp_age": "مدة التوظيف تتجاوز المدة المنطقية مقارنة بعمر المتقدم.",
        "err_fam": "يجب أن يكون عدد أفراد الأسرة 1 على الأقل.",
        "err_children": "يجب أن يكون عدد الأطفال أقل من إجمالي عدد أفراد الأسرة.",
        "preset_low": "متقدم منخفض المخاطرة (عينة)",
        "preset_mid": "متقدم متوسط / حدي المخاطرة (عينة)",
        "preset_high": "متقدم مرتفع المخاطرة (عينة)",
    },
}

FEATURE_LABELS_AR = {
    "EXT_SOURCE_MEAN": "متوسط التقييمات الائتمانية الخارجية",
    "EXT_SOURCE_1": "التقييم الائتماني الخارجي 1",
    "EXT_SOURCE_2": "التقييم الائتماني الخارجي 2",
    "EXT_SOURCE_3": "التقييم الائتماني الخارجي 3",
    "EXT_SOURCE_STD": "تباين التقييمات الائتمانية الخارجية",
    "EXT_SOURCE_MISSING_COUNT": "عدد التقييمات الخارجية المفقودة",
    "CREDIT_TERM": "معدل القسط إلى القرض (Credit Term)",
    "CREDIT_TO_GOODS_RATIO": "نسبة مبلغ القرض إلى سعر السلعة",
    "CREDIT_TO_INCOME_RATIO": "نسبة مبلغ القرض إلى الدخل السنوي",
    "ANNUITY_TO_INCOME_RATIO": "نسبة القسط السنوي إلى الدخل",
    "AGE_YEARS": "عمر المتقدم (بالسنوات)",
    "EMPLOYED_YEARS": "مدة التوظيف الحالية (بالسنوات)",
    "EMPLOYED_TO_AGE_RATIO": "نسبة سنوات العمل إلى العمر",
    "ID_PUBLISH_YEARS": "السنوات منذ إصدار الهوية",
    "REGISTRATION_YEARS": "السنوات منذ تحديث التسجيل",
    "LAST_PHONE_CHANGE_YEARS": "السنوات منذ آخر تغيير للهاتف",
    "AMT_CREDIT": "إجمالي مبلغ القرض",
    "AMT_ANNUITY": "القسط الدوري المجدول",
    "AMT_GOODS_PRICE": "سعر السلعة الممولة",
    "AMT_INCOME_TOTAL": "الدخل السنوي المبلغ عنه",
    "INCOME_PER_FAMILY_MEMBER": "نصيب الفرد من الدخل الأسري",
    "DAYS_EMPLOYED_ANOM": "مؤشر التقاعد / التوظيف غير التقليدي",
    "CODE_GENDER_F": "النوع: أنثى",
    "CODE_GENDER_M": "النوع: ذكر",
    "NAME_EDUCATION_TYPE_Higher education": "التعليم: تعليم عالي",
}


def inject_custom_css(lang: str) -> None:
    is_rtl = lang == "ar"
    direction = "rtl" if is_rtl else "ltr"
    align = "right" if is_rtl else "left"
    banner_border = "border-right: 4px solid #1E3A8A;" if is_rtl else "border-left: 4px solid #1E3A8A;"
    note_border = "border-right: 3px solid #64748B;" if is_rtl else "border-left: 3px solid #64748B;"
    font_import = (
        "@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&display=swap');"
        if is_rtl
        else ""
    )
    font_family = "'Cairo', 'Segoe UI', sans-serif" if is_rtl else "'Inter', 'Segoe UI', system-ui, sans-serif"

    st.markdown(
        f"""
        <style>
        {font_import}
        :root {{
            --primary-color: #1E3A8A;
        }}
        html, body, .stApp {{
            background-color: #F4F6F9;
            color: #0F172A;
            font-family: {font_family};
        }}
        .main .block-container {{
            direction: {direction};
            text-align: {align};
            padding-top: 1.35rem;
            padding-bottom: 2rem;
            max-width: 1240px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
            direction: {direction};
            text-align: {align};
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.1rem;
            padding-bottom: 1.2rem;
        }}
        h1 {{
            font-size: 1.75rem !important;
            font-weight: 700 !important;
            color: #1E3A8A !important;
            margin-bottom: 0.15rem !important;
            letter-spacing: -0.015em;
        }}
        h2, h3 {{
            color: #0F172A !important;
            font-weight: 600 !important;
            font-size: 1.15rem !important;
        }}
        .header-subtitle {{
            color: #475569;
            font-size: 0.9rem;
            margin-bottom: 0.75rem;
        }}
        .governance-banner {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            {banner_border}
            border-radius: 6px;
            padding: 0.7rem 1rem;
            margin-bottom: 1rem;
            font-size: 0.86rem;
            color: #334155;
            line-height: 1.5;
        }}
        .governance-banner strong {{
            color: #0F172A;
        }}
        .method-note {{
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            {note_border}
            border-radius: 6px;
            padding: 0.65rem 0.95rem;
            margin-top: 0.5rem;
            margin-bottom: 0.85rem;
            font-size: 0.83rem;
            color: #475569;
            line-height: 1.5;
        }}
        .metric-card {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            min-height: 118px;
        }}
        .metric-card-hero {{
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 3px solid #1E3A8A;
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            min-height: 118px;
        }}
        .metric-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: #64748B;
            margin-bottom: 0.3rem;
            font-weight: 600;
        }}
        .metric-value {{
            font-size: 1.4rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            direction: ltr;
            unicode-bidi: isolate;
            display: inline-block;
        }}
        .metric-value-hero {{
            font-size: 1.85rem;
            font-weight: 700;
            color: #1E3A8A;
            line-height: 1.15;
            direction: ltr;
            unicode-bidi: isolate;
            display: inline-block;
        }}
        .metric-note {{
            font-size: 0.77rem;
            color: #64748B;
            margin-top: 0.3rem;
        }}
        .provenance-card {{
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.7rem 0.85rem;
            font-size: 0.8rem;
            color: #334155;
            line-height: 1.6;
            margin-top: 0.35rem;
            direction: ltr;
            text-align: left;
        }}
        .provenance-card strong {{
            color: #0F172A;
        }}
        .status-badge-high {{
            display: inline-block;
            background-color: #FEF2F2;
            color: #B91C1C;
            border: 1px solid #FECACA;
            border-radius: 4px;
            padding: 0.24rem 0.6rem;
            font-size: 0.84rem;
            font-weight: 600;
        }}
        .status-badge-low {{
            display: inline-block;
            background-color: #F0FDFA;
            color: #0F766E;
            border: 1px solid #99F6E4;
            border-radius: 4px;
            padding: 0.24rem 0.6rem;
            font-size: 0.84rem;
            font-weight: 600;
        }}
        .section-caption {{
            color: #475569;
            font-size: 0.85rem;
            margin-bottom: 0.65rem;
        }}
        .ltr-num {{
            direction: ltr;
            unicode-bidi: isolate;
            display: inline-block;
        }}
        div[data-baseweb="tab-list"] {{
            gap: 1.1rem;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 0.6rem;
        }}
        div[data-baseweb="tab-highlight"] {{
            background-color: #1E3A8A !important;
        }}
        button[data-baseweb="tab"] {{
            color: #475569 !important;
            font-weight: 500 !important;
            padding-bottom: 0.5rem !important;
            font-size: 0.92rem !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #1E3A8A !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stSlider"] div[role="slider"] {{
            background-color: #1E3A8A !important;
            border-color: #1E3A8A !important;
        }}
        div[data-testid="stSlider"] div[data-testid="stThumbValue"] {{
            color: #1E3A8A !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stButton"] button {{
            background-color: #FFFFFF;
            color: #1E3A8A;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            font-weight: 500;
            font-size: 0.83rem;
            padding: 0.35rem 0.65rem;
        }}
        div[data-testid="stButton"] button:hover {{
            border-color: #1E3A8A;
            background-color: #EFF6FF;
            color: #1E3A8A;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: #FFFFFF;
            border-color: #E2E8F0 !important;
            border-radius: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts():
    required_files = [
        "best_model_pipeline.joblib",
        "feature_schema.json",
        "eval_summary.joblib",
        "demo_samples.joblib",
    ]
    missing = [f for f in required_files if not (ARTIFACTS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required artifact(s) in {ARTIFACTS_DIR}: {', '.join(missing)}")

    pipeline = joblib.load(ARTIFACTS_DIR / "best_model_pipeline.joblib")
    with open(ARTIFACTS_DIR / "feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    eval_summary = joblib.load(ARTIFACTS_DIR / "eval_summary.joblib")
    demo_samples = joblib.load(ARTIFACTS_DIR / "demo_samples.joblib")
    explainer = shap.TreeExplainer(pipeline.named_steps["clf"])
    feature_names_out = pipeline.named_steps["prep"].get_feature_names_out().tolist()
    return pipeline, schema, eval_summary, demo_samples, explainer, feature_names_out


def add_domain_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    eps = 1e-6

    df["CREDIT_TO_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + eps)
    df["ANNUITY_TO_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + eps)
    df["CREDIT_TO_GOODS_RATIO"] = df["AMT_CREDIT"] / (df["AMT_GOODS_PRICE"] + eps)
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + eps)
    df["EMPLOYED_TO_AGE_RATIO"] = df["EMPLOYED_YEARS"] / (df["AGE_YEARS"] + eps)
    df["INCOME_PER_FAMILY_MEMBER"] = df["AMT_INCOME_TOTAL"] / (df["CNT_FAM_MEMBERS"] + eps)

    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df.columns]
    df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
    df["EXT_SOURCE_STD"] = df[ext_cols].std(axis=1)
    df["EXT_SOURCE_MISSING_COUNT"] = df[ext_cols].isnull().sum(axis=1)

    return df


def extract_positive_shap(raw_shap, raw_expected):
    if isinstance(raw_shap, list):
        sv = np.asarray(raw_shap[1], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        sv = arr[:, :, 1] if arr.ndim == 3 else arr

    if isinstance(raw_expected, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(raw_expected, dtype=float).ravel()
        ev = float(ev_arr[1]) if len(ev_arr) > 1 else float(ev_arr[0])
    else:
        ev = float(raw_expected)
    return sv, ev


def format_feature_label(feat_name: str, label_map: dict, lang: str = "en") -> str:
    if lang == "ar" and feat_name in FEATURE_LABELS_AR:
        return FEATURE_LABELS_AR[feat_name]
    if feat_name in label_map:
        return label_map[feat_name]
    return feat_name.replace("_", " ").title()


def build_base_record(schema: dict, preset_record: dict | None = None) -> dict:
    record = {}
    num_bounds = schema["numeric_train_bounds"]
    cat_values = schema["categorical_train_values"]

    for col in schema["raw_feature_names"]:
        if preset_record is not None and col in preset_record:
            val = preset_record[col]
            if isinstance(val, float) and np.isnan(val):
                record[col] = np.nan
            else:
                record[col] = val
        elif col in num_bounds:
            record[col] = num_bounds[col]["median"]
        elif col in cat_values and len(cat_values[col]) > 0:
            record[col] = cat_values[col][0]
        else:
            record[col] = np.nan
    return record


def validate_inputs(inputs: dict, schema: dict, t: dict) -> list[str]:
    errors = []
    if inputs["AMT_INCOME_TOTAL"] <= 0:
        errors.append(t["err_income"])
    if inputs["AMT_CREDIT"] <= 0:
        errors.append(t["err_credit"])
    if inputs["AMT_ANNUITY"] <= 0:
        errors.append(t["err_annuity"])
    if inputs["AMT_GOODS_PRICE"] <= 0:
        errors.append(t["err_goods"])
    if inputs["AMT_ANNUITY"] > inputs["AMT_CREDIT"]:
        errors.append(t["err_annuity_gt_credit"])
    if not (18.0 <= inputs["AGE_YEARS"] <= 100.0):
        errors.append(t["err_age"])
    if not inputs["DAYS_EMPLOYED_ANOM"]:
        if inputs["EMPLOYED_YEARS"] < 0:
            errors.append(t["err_emp_neg"])
        elif inputs["EMPLOYED_YEARS"] > max(0.0, inputs["AGE_YEARS"] - 14.0):
            errors.append(t["err_emp_age"])
    if inputs["CNT_FAM_MEMBERS"] < 1:
        errors.append(t["err_fam"])
    if inputs["CNT_CHILDREN"] >= inputs["CNT_FAM_MEMBERS"]:
        errors.append(t["err_children"])

    for ext_col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        val = inputs[ext_col]
        if val is not None and not np.isnan(val):
            if not (0.0 <= val <= 1.0):
                errors.append(f"{ext_col} must be within [0.00, 1.00].")

    cat_values = schema["categorical_train_values"]
    for cat_col in ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS"]:
        val = inputs.get(cat_col)
        if val is not None and cat_col in cat_values and val not in cat_values[cat_col]:
            errors.append(f"Unrecognized category '{val}' for {cat_col}.")

    return errors


def assemble_model_dataframe(base_record: dict, user_inputs: dict, schema: dict) -> pd.DataFrame:
    row = dict(base_record)
    row.update(user_inputs)
    if row.get("DAYS_EMPLOYED_ANOM") == 1:
        row["EMPLOYED_YEARS"] = np.nan

    raw_df = pd.DataFrame([row])[schema["raw_feature_names"]]
    eng_df = add_domain_features(raw_df)

    expected_cols = schema["engineered_feature_names"]
    missing_cols = [c for c in expected_cols if c not in eng_df.columns]
    if missing_cols:
        raise ValueError(f"Feature schema mismatch. Missing columns: {missing_cols}")

    eng_df = eng_df[expected_cols].copy()
    for col in schema["categorical_columns"]:
        eng_df[col] = eng_df[col].astype(object).where(eng_df[col].notnull(), np.nan)
    return eng_df


def plot_risk_gauge(prob: float, threshold: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.0, 1.15), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.barh([0], [1.0], height=0.32, color="#E2E8F0", edgecolor="none")
    bar_color = RISK_HIGH if prob >= threshold else RISK_LOW
    ax.barh([0], [min(prob, 1.0)], height=0.32, color=bar_color, edgecolor="none")

    ax.axvline(threshold, color=SLATE_DARK, linestyle="--", linewidth=1.6)
    ax.text(
        min(threshold + 0.012, 0.78),
        0.24,
        f"Review Threshold: {threshold * 100:.1f}%",
        color=SLATE_DARK,
        fontsize=8.3,
        fontweight="bold",
        va="bottom",
    )
    ax.text(
        min(prob + 0.012, 0.78),
        -0.28,
        f"Estimated Risk: {prob * 100:.2f}%",
        color=bar_color,
        fontsize=8.3,
        fontweight="bold",
        va="top",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.50, 0.50)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.2, color=SLATE_MUTED)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BORDER_LIGHT)
    plt.tight_layout(pad=0.3)
    return fig


def plot_local_shap(shap_row: np.ndarray, val_row: pd.Series, feat_names: list, label_map: dict, top_n: int = 10) -> plt.Figure:
    df_local = pd.DataFrame({
        "feature": feat_names,
        "label": [format_feature_label(f, label_map, lang="en") for f in feat_names],
        "value": [float(val_row[f]) for f in feat_names],
        "shap": shap_row,
        "abs_shap": np.abs(shap_row),
    }).sort_values(by="abs_shap", ascending=False).head(top_n)

    df_local = df_local.sort_values(by="shap", ascending=True)
    colors = [RISK_HIGH if v > 0 else RISK_LOW for v in df_local["shap"]]

    fig, ax = plt.subplots(figsize=(9.5, 4.1), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.barh(df_local["label"], df_local["shap"], color=colors, height=0.58)
    ax.axvline(0.0, color=SLATE_DARK, linewidth=0.9)
    ax.margins(x=0.18)
    ax.grid(axis="x", color=BORDER_LIGHT, linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)

    for idx, (_, row) in enumerate(df_local.iterrows()):
        offset = 0.015 if row["shap"] >= 0 else -0.015
        ha = "left" if row["shap"] >= 0 else "right"
        ax.text(
            row["shap"] + offset,
            idx,
            f"{row['shap']:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.2,
            color=SLATE_DARK,
        )

    ax.set_xlabel("SHAP Impact in Log-Odds (Red = Risk-Increasing, Teal = Risk-Decreasing)", fontsize=8.8, color=SLATE_MUTED)
    ax.tick_params(axis="y", labelsize=8.6, colors=SLATE_DARK)
    ax.tick_params(axis="x", labelsize=8.4, colors=SLATE_MUTED)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(BORDER_LIGHT)
    ax.spines["bottom"].set_color(BORDER_LIGHT)
    plt.tight_layout()
    return fig


def plot_global_shap(global_shap_df: pd.DataFrame, label_map: dict) -> plt.Figure:
    top_df = global_shap_df.head(15).copy()
    top_df["label"] = [format_feature_label(f, label_map, lang="en") for f in top_df["feature"]]
    top_df = top_df.sort_values(by="mean_abs_shap", ascending=True)

    fig, ax = plt.subplots(figsize=(9.2, 4.7), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.barh(top_df["label"], top_df["mean_abs_shap"], color=PRIMARY_NAVY, height=0.58)
    ax.margins(x=0.14)
    ax.grid(axis="x", color=BORDER_LIGHT, linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)

    for idx, (_, row) in enumerate(top_df.iterrows()):
        ax.text(
            row["mean_abs_shap"] + 0.005,
            idx,
            f"{row['mean_abs_shap']:.4f}",
            va="center",
            ha="left",
            fontsize=8.1,
            color=SLATE_DARK,
        )

    ax.set_xlabel("Mean |SHAP Value| in Log-Odds (Global Feature Impact)", fontsize=8.8, color=SLATE_MUTED)
    ax.tick_params(axis="y", labelsize=8.5, colors=SLATE_DARK)
    ax.tick_params(axis="x", labelsize=8.4, colors=SLATE_MUTED)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(BORDER_LIGHT)
    ax.spines["bottom"].set_color(BORDER_LIGHT)
    plt.tight_layout()
    return fig


def plot_subgroup_chart(sub_df: pd.DataFrame, title_label: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.grid(axis="y", color=BORDER_LIGHT, linestyle="-", linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color(BORDER_LIGHT)
        ax.spines["bottom"].set_color(BORDER_LIGHT)

    x = np.arange(len(sub_df))
    labels = sub_df["subgroup"].astype(str).tolist()

    axes[0].bar(x, sub_df["roc_auc"], width=0.48, color=PRIMARY_NAVY)
    axes[0].set_ylim(0.60, 0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.4, color=SLATE_DARK)
    axes[0].set_ylabel("ROC-AUC", fontsize=8.8, color=SLATE_MUTED)
    axes[0].set_title(f"Discrimination (ROC-AUC) by {title_label}", fontsize=9.8, color=SLATE_DARK)

    w = 0.34
    axes[1].bar(x - w / 2, sub_df["recall_tpr"], width=w, color=RISK_LOW, label="Recall (TPR)")
    axes[1].bar(x + w / 2, sub_df["fpr"], width=w, color=RISK_AMBER, label="False Positive Rate")
    axes[1].set_ylim(0.0, max(0.75, float(sub_df["recall_tpr"].max()) + 0.12))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.4, color=SLATE_DARK)
    axes[1].set_ylabel("Rate", fontsize=8.8, color=SLATE_MUTED)
    axes[1].set_title(f"Recall & False Positive Rate by {title_label}", fontsize=9.8, color=SLATE_DARK)
    axes[1].legend(frameon=False, fontsize=8.4)

    plt.tight_layout()
    return fig


def sync_form_state_from_preset(preset_record: dict, schema: dict) -> None:
    base = build_base_record(schema, preset_record)
    st.session_state["inp_income"] = float(base["AMT_INCOME_TOTAL"]) if pd.notnull(base["AMT_INCOME_TOTAL"]) else 150000.0
    st.session_state["inp_credit"] = float(base["AMT_CREDIT"]) if pd.notnull(base["AMT_CREDIT"]) else 500000.0
    st.session_state["inp_annuity"] = float(base["AMT_ANNUITY"]) if pd.notnull(base["AMT_ANNUITY"]) else 25000.0
    st.session_state["inp_goods"] = float(base["AMT_GOODS_PRICE"]) if pd.notnull(base["AMT_GOODS_PRICE"]) else 450000.0
    st.session_state["inp_age"] = float(base["AGE_YEARS"]) if pd.notnull(base["AGE_YEARS"]) else 38.0
    st.session_state["inp_emp_anom"] = bool(int(base.get("DAYS_EMPLOYED_ANOM", 0)) == 1)
    st.session_state["inp_emp_years"] = float(base["EMPLOYED_YEARS"]) if pd.notnull(base["EMPLOYED_YEARS"]) else 5.0
    st.session_state["inp_fam"] = int(round(float(base["CNT_FAM_MEMBERS"]))) if pd.notnull(base["CNT_FAM_MEMBERS"]) else 2
    st.session_state["inp_children"] = int(round(float(base["CNT_CHILDREN"]))) if pd.notnull(base["CNT_CHILDREN"]) else 0

    for cat_key, col_name in [
        ("inp_contract", "NAME_CONTRACT_TYPE"),
        ("inp_gender", "CODE_GENDER"),
        ("inp_income_type", "NAME_INCOME_TYPE"),
        ("inp_education", "NAME_EDUCATION_TYPE"),
        ("inp_family", "NAME_FAMILY_STATUS"),
    ]:
        options = schema["categorical_train_values"].get(col_name, [])
        val = base.get(col_name)
        st.session_state[cat_key] = str(val) if pd.notnull(val) and str(val) in options else (options[0] if options else "")

    for idx_ext, ext_col in enumerate(["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"], start=1):
        val = base.get(ext_col)
        is_missing = val is None or (isinstance(val, float) and np.isnan(val))
        st.session_state[f"inp_ext{idx_ext}_missing"] = bool(is_missing)
        st.session_state[f"inp_ext{idx_ext}"] = 0.50 if is_missing else float(np.clip(val, 0.0, 1.0))


def main() -> None:
    try:
        pipeline, schema, eval_summary, demo_samples, explainer, feature_names_out = load_artifacts()
    except Exception as exc:
        st.error(f"Application startup failed: {exc}")
        st.stop()

    opt_f1_th = float(eval_summary["opt_f1_threshold"])
    high_rec_th = float(eval_summary["high_recall_threshold"])
    cal_justified = bool(eval_summary["calibration_justified"])
    label_map = eval_summary["feature_labels"]
    preset_keys = list(demo_samples.keys())

    if "lang_choice" not in st.session_state:
        st.session_state["lang_choice"] = "English"
    if "threshold" not in st.session_state:
        st.session_state["threshold"] = opt_f1_th
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = preset_keys[0]
        sync_form_state_from_preset(demo_samples[preset_keys[0]], schema)

    lang = "ar" if st.session_state["lang_choice"] == "العربية" else "en"
    t = TEXTS[lang]
    inject_custom_css(lang)

    preset_display_map = {
        "Low-Risk Applicant (Sample)": t["preset_low"],
        "Borderline / Moderate-Risk Applicant (Sample)": t["preset_mid"],
        "High-Risk Applicant (Sample)": t["preset_high"],
    }

    def on_preset_change() -> None:
        chosen = st.session_state["active_preset"]
        sync_form_state_from_preset(demo_samples[chosen], schema)

    def set_threshold(val: float) -> None:
        st.session_state["threshold"] = val

    with st.sidebar:
        st.radio(
            t["sidebar_lang"],
            options=["English", "العربية"],
            horizontal=True,
            key="lang_choice",
        )

        st.markdown(f"### {t['sidebar_controls']}")
        st.selectbox(
            t["sample_label"],
            options=preset_keys,
            format_func=lambda k: preset_display_map.get(k, k),
            key="active_preset",
            on_change=on_preset_change,
            help=t["sample_help"],
        )

        st.markdown(f"#### {t['threshold_header']}")
        threshold = st.slider(
            t["threshold_label"],
            min_value=0.05,
            max_value=0.50,
            step=0.005,
            key="threshold",
            format="%.3f",
            help=t["threshold_help"],
        )

        st.button(
            f"{t['btn_max_f1']} ({opt_f1_th:.3f})",
            on_click=set_threshold,
            args=(opt_f1_th,),
            use_container_width=True,
        )
        st.button(
            f"{t['btn_high_rec']} ({high_rec_th:.3f})",
            on_click=set_threshold,
            args=(high_rec_th,),
            use_container_width=True,
        )

        st.markdown(f"#### {t['provenance_header']}")
        st.markdown(
            f'<div class="provenance-card">'
            f"<strong>Model:</strong> {eval_summary['best_model_name']}<br>"
            f"<strong>Holdout ROC-AUC:</strong> {eval_summary['test_roc_auc']:.4f}<br>"
            f"<strong>Holdout PR-AUC:</strong> {eval_summary['test_pr_auc']:.4f}<br>"
            f"<strong>Brier / ECE:</strong> {eval_summary['test_brier']:.5f} / 0.00091<br>"
            f"<strong>Schema:</strong> {len(schema['engineered_feature_names'])} features"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.title(t["page_title"])
    st.markdown(f'<div class="header-subtitle">{t["subtitle"]}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="governance-banner"><strong>{t["gov_title"]}</strong> {t["gov_body"]}</div>',
        unsafe_allow_html=True,
    )

    tab_review, tab_model = st.tabs([t["tab_review"], t["tab_model"]])

    with tab_review:
        results_top_container = st.container()
        sub_inputs, sub_shap = st.tabs([t["subtab_inputs"], t["subtab_shap"]])

        with sub_inputs:
            st.markdown(f'<div class="section-caption">{t["inputs_caption"]}</div>', unsafe_allow_html=True)
            col_fin, col_demo, col_ext = st.columns(3, gap="medium")

            with col_fin:
                with st.container(border=True):
                    st.markdown(f"**{t['sec_financial']}**")
                    amt_income = st.number_input(t["f_income"], min_value=0.0, max_value=50000000.0, step=5000.0, key="inp_income", help=t["f_income_help"])
                    amt_credit = st.number_input(t["f_credit"], min_value=0.0, max_value=10000000.0, step=10000.0, key="inp_credit", help=t["f_credit_help"])
                    amt_annuity = st.number_input(t["f_annuity"], min_value=0.0, max_value=1000000.0, step=1000.0, key="inp_annuity", help=t["f_annuity_help"])
                    amt_goods = st.number_input(t["f_goods"], min_value=0.0, max_value=10000000.0, step=10000.0, key="inp_goods", help=t["f_goods_help"])
                    contract_type = st.selectbox(t["f_contract"], options=schema["categorical_train_values"]["NAME_CONTRACT_TYPE"], key="inp_contract")

            with col_demo:
                with st.container(border=True):
                    st.markdown(f"**{t['sec_profile']}**")
                    c_a1, c_a2 = st.columns(2)
                    age_years = c_a1.number_input(t["f_age"], min_value=18.0, max_value=100.0, step=0.5, key="inp_age")
                    emp_years = c_a2.number_input(
                        t["f_emp_years"],
                        min_value=0.0,
                        max_value=60.0,
                        step=0.5,
                        disabled=bool(st.session_state.get("inp_emp_anom", False)),
                        key="inp_emp_years",
                    )
                    emp_anom = st.checkbox(t["f_emp_anom"], key="inp_emp_anom", help=t["f_emp_anom_help"])
                    c_h1, c_h2 = st.columns(2)
                    fam_members = c_h1.number_input(t["f_fam"], min_value=1, max_value=20, step=1, key="inp_fam")
                    cnt_children = c_h2.number_input(t["f_children"], min_value=0, max_value=19, step=1, key="inp_children")
                    c_g1, c_g2 = st.columns(2)
                    gender = c_g1.selectbox(t["f_gender"], options=schema["categorical_train_values"]["CODE_GENDER"], key="inp_gender")
                    family_status = c_g2.selectbox(t["f_family"], options=schema["categorical_train_values"]["NAME_FAMILY_STATUS"], key="inp_family")
                    income_type = st.selectbox(t["f_income_type"], options=schema["categorical_train_values"]["NAME_INCOME_TYPE"], key="inp_income_type")
                    education = st.selectbox(t["f_education"], options=schema["categorical_train_values"]["NAME_EDUCATION_TYPE"], key="inp_education")

            with col_ext:
                with st.container(border=True):
                    st.markdown(f"**{t['sec_external']}**")
                    ext1_miss = st.checkbox(t["f_ext1_miss"], key="inp_ext1_missing")
                    ext1_val = st.slider(t["f_ext1"], 0.0, 1.0, step=0.01, disabled=ext1_miss, key="inp_ext1", help=t["ext_help"])

                    ext2_miss = st.checkbox(t["f_ext2_miss"], key="inp_ext2_missing")
                    ext2_val = st.slider(t["f_ext2"], 0.0, 1.0, step=0.01, disabled=ext2_miss, key="inp_ext2", help=t["ext_help"])

                    ext3_miss = st.checkbox(t["f_ext3_miss"], key="inp_ext3_missing")
                    ext3_val = st.slider(t["f_ext3"], 0.0, 1.0, step=0.01, disabled=ext3_miss, key="inp_ext3", help=t["ext_help"])

        user_inputs = {
            "AMT_INCOME_TOTAL": float(amt_income),
            "AMT_CREDIT": float(amt_credit),
            "AMT_ANNUITY": float(amt_annuity),
            "AMT_GOODS_PRICE": float(amt_goods),
            "NAME_CONTRACT_TYPE": contract_type,
            "AGE_YEARS": float(age_years),
            "DAYS_EMPLOYED_ANOM": 1 if emp_anom else 0,
            "EMPLOYED_YEARS": np.nan if emp_anom else float(emp_years),
            "CNT_FAM_MEMBERS": float(fam_members),
            "CNT_CHILDREN": int(cnt_children),
            "CODE_GENDER": gender,
            "NAME_INCOME_TYPE": income_type,
            "NAME_EDUCATION_TYPE": education,
            "NAME_FAMILY_STATUS": family_status,
            "EXT_SOURCE_1": np.nan if ext1_miss else float(ext1_val),
            "EXT_SOURCE_2": np.nan if ext2_miss else float(ext2_val),
            "EXT_SOURCE_3": np.nan if ext3_miss else float(ext3_val),
        }

        validation_errors = validate_inputs(user_inputs, schema, t)
        if validation_errors:
            with results_top_container:
                for err in validation_errors:
                    st.error(err)
            st.stop()

        base_record = build_base_record(schema, demo_samples[st.session_state["active_preset"]])
        input_df = assemble_model_dataframe(base_record, user_inputs, schema)

        prob = float(pipeline.predict_proba(input_df)[0, 1])
        flagged = prob >= threshold
        prob_label = t["prob_calibrated"] if cal_justified else t["prob_score"]

        with results_top_container:
            st.subheader(t["risk_summary_header"])
            k1, k2, k3, k4 = st.columns([1.25, 1.15, 1.0, 1.0])

            with k1:
                hero_color = RISK_HIGH if flagged else PRIMARY_NAVY
                st.markdown(
                    f'<div class="metric-card-hero" style="border-top-color:{hero_color};">'
                    f'<div class="metric-label">{prob_label}</div>'
                    f'<div class="metric-value-hero" style="color:{hero_color};">{prob * 100:.2f}%</div>'
                    f'<div class="metric-note">{t["prob_note"]}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with k2:
                badge_cls = "status-badge-high" if flagged else "status-badge-low"
                badge_txt = t["queue_high"] if flagged else t["queue_low"]
                delta_pp = (prob - threshold) * 100
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">{t["queue_label"]}</div>'
                    f'<div style="margin-top:0.2rem;"><span class="{badge_cls}">{badge_txt}</span></div>'
                    f'<div class="metric-note"><span class="ltr-num">{delta_pp:+.2f} pp</span> {t["vs_cutoff"]} (<span class="ltr-num">{threshold * 100:.1f}%</span>)</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with k3:
                credit_term = float(input_df["CREDIT_TERM"].iloc[0])
                credit_to_goods = float(input_df["CREDIT_TO_GOODS_RATIO"].iloc[0])
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">{t["ratios_label"]}</div>'
                    f'<div class="metric-value">{credit_term:.3f} / {credit_to_goods:.2f}x</div>'
                    f'<div class="metric-note">{t["ratios_note"]}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with k4:
                ext_mean = input_df["EXT_SOURCE_MEAN"].iloc[0]
                ext_txt = t["unavailable"] if pd.isnull(ext_mean) else f"{float(ext_mean):.3f}"
                miss_cnt = int(input_df["EXT_SOURCE_MISSING_COUNT"].iloc[0])
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">{t["ext_mean_label"]}</div>'
                    f'<div class="metric-value">{ext_txt}</div>'
                    f'<div class="metric-note"><span class="ltr-num">{miss_cnt}</span> {t["ext_missing_note"]}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
            gauge_fig = plot_risk_gauge(prob, threshold)
            st.pyplot(gauge_fig, use_container_width=True)
            plt.close(gauge_fig)

        with sub_shap:
            X_trans = pd.DataFrame(pipeline.named_steps["prep"].transform(input_df), columns=feature_names_out)
            raw_sv = explainer.shap_values(X_trans)
            sv_pos, _ = extract_positive_shap(raw_sv, explainer.expected_value)
            shap_row = sv_pos[0]

            st.markdown(f'<div class="section-caption">{t["shap_caption"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="method-note">{t["shap_logodds_note"]}</div>', unsafe_allow_html=True)

            shap_fig = plot_local_shap(shap_row, X_trans.iloc[0], feature_names_out, label_map, top_n=10)
            st.pyplot(shap_fig, use_container_width=True)
            plt.close(shap_fig)

            local_df = pd.DataFrame({
                t["col_factor"]: [format_feature_label(f, label_map, lang=lang) for f in feature_names_out],
                t["col_value"]: [round(float(X_trans.iloc[0][f]), 4) for f in feature_names_out],
                t["col_impact"]: np.round(shap_row, 4),
            })

            col_cfg = {
                t["col_factor"]: st.column_config.TextColumn(t["col_factor"], width="large"),
                t["col_value"]: st.column_config.NumberColumn(t["col_value"], format="%.4f", width="small"),
                t["col_impact"]: st.column_config.NumberColumn(t["col_impact"], format="%+.4f", width="small"),
            }

            col_up, col_down = st.columns(2, gap="medium")
            with col_up:
                with st.container(border=True):
                    st.markdown(f"**{t['risk_up_title']}**")
                    up_df = local_df[local_df[t["col_impact"]] > 0].sort_values(by=t["col_impact"], ascending=False).head(5)
                    st.dataframe(up_df, column_config=col_cfg, use_container_width=True, hide_index=True)

            with col_down:
                with st.container(border=True):
                    st.markdown(f"**{t['risk_down_title']}**")
                    down_df = local_df[local_df[t["col_impact"]] < 0].sort_values(by=t["col_impact"], ascending=True).head(5)
                    st.dataframe(down_df, column_config=col_cfg, use_container_width=True, hide_index=True)

    with tab_model:
        sub_holdout, sub_global, sub_fair = st.tabs([
            t["subtab_holdout"],
            t["subtab_global"],
            t["subtab_fairness"],
        ])

        with sub_holdout:
            st.subheader(t["holdout_header"])
            test_n = int(
                eval_summary["test_metrics_table"].iloc[0][["TP", "FP", "FN", "TN"]].sum()
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(t["m_roc"], f"{eval_summary['test_roc_auc']:.4f}", help=t["m_roc_help"])
            m2.metric(t["m_pr"], f"{eval_summary['test_pr_auc']:.4f}", help=t["m_pr_help"])
            m3.metric(t["m_brier"], f"{eval_summary['test_brier']:.5f}", help=t["m_brier_help"])
            m4.metric(t["m_ece"], "0.00091", help=t["m_ece_help"])
            m5.metric(t["m_samples"], f"{test_n:,}", help=t["m_samples_help"])

            st.markdown(f"**{t['op_table_title']}**")
            op_df = eval_summary["test_metrics_table"].copy()
            st.dataframe(
                op_df,
                column_config={
                    "operating_point": st.column_config.TextColumn("Operating Point", width="medium"),
                    "threshold": st.column_config.NumberColumn("Threshold", format="%.3f"),
                    "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                    "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                    "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                    "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                    "fpr": st.column_config.NumberColumn("FPR", format="%.4f"),
                    "flag_rate_pct": st.column_config.NumberColumn("Flag Rate (%)", format="%.2f%%"),
                    "TP": st.column_config.NumberColumn("TP", format="%d"),
                    "FP": st.column_config.NumberColumn("FP", format="%d"),
                    "FN": st.column_config.NumberColumn("FN", format="%d"),
                    "TN": st.column_config.NumberColumn("TN", format="%d"),
                },
                use_container_width=True,
                hide_index=True,
            )

        with sub_global:
            st.subheader(t["global_shap_header"])
            st.markdown(f'<div class="section-caption">{t["global_shap_caption"]}</div>', unsafe_allow_html=True)
            g_fig = plot_global_shap(eval_summary["global_shap_top20"], label_map)
            st.pyplot(g_fig, use_container_width=True)
            plt.close(g_fig)

        with sub_fair:
            st.subheader(t["fairness_header"])
            st.markdown(f'<div class="section-caption">{t["fairness_caption"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="method-note">{t["fairness_nuance"]}</div>', unsafe_allow_html=True)

            subgroup_choice = st.radio(
                t["subgroup_select"],
                options=["Gender (CODE_GENDER)", "Age Group (AGE_GROUP)", "Education (NAME_EDUCATION_TYPE)"],
                horizontal=True,
            )

            if subgroup_choice == "Gender (CODE_GENDER)":
                sub_df = eval_summary["gender_fairness"]
                sub_label = "Gender"
            elif subgroup_choice == "Age Group (AGE_GROUP)":
                sub_df = eval_summary["age_fairness"]
                sub_label = "Age Group"
            else:
                sub_df = eval_summary["education_fairness"]
                sub_label = "Education"

            st.dataframe(sub_df, use_container_width=True, hide_index=True)
            sub_fig = plot_subgroup_chart(sub_df, sub_label)
            st.pyplot(sub_fig, use_container_width=True)
            plt.close(sub_fig)

            st.markdown(f"**{t['parity_title']}**")
            st.dataframe(eval_summary["parity_gaps"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()