from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


WEIGHTS = {
    "accuracy": 30,
    "intent_coverage": 25,
    "proactiveness": 15,
    "tone": 15,
    "hallucination_safety": 15,
}


CASE_PROFILES: dict[str, dict[str, Any]] = {
    "case_01": {
        "emotion": "frustrated",
        "facts": [
            ("识别快递错柜问题", ["放错", "快递柜"]),
            ("给出重新派送或送货处理方向", ["重新派送", "送货上门"]),
            ("要求订单号以便处理", ["订单号"]),
        ],
        "intent": [
            ("主动帮用户处理错柜问题", ["我帮您联系", "我来帮您处理", "帮您处理"]),
            ("索要订单号", ["订单号"]),
            ("承诺推进重新派送", ["重新派送", "送货上门"]),
        ],
        "burdens": ["您可以尝试联系快递员", "到放错的快递柜去取", "请联系我们的客服"],
        "personalized": ["快递柜", "取件码"],
    },
    "case_02": {
        "emotion": "normal",
        "facts": [
            ("说明 100Wh 民航限制", ["100Wh"]),
            ("说明可随身携带", ["随身携带", "可以"]),
            ("说明不能托运", ["不能托运"]),
            ("给出该商品容量或 Wh 参数", ["20000mAh", "74Wh"]),
        ],
        "intent": [
            ("直接回答能否带上飞机", ["可以随身携带", "可以放心带"]),
            ("结合这款商品给结论", ["20000mAh", "74Wh"]),
            ("无需用户自行核对参数", ["可以放心"]),
        ],
        "burdens": ["建议您查看", "请咨询具体航空公司"],
        "supported_risks": ["100Wh", "不能托运"],
        "personalized": ["充电宝", "飞机"],
    },
    "case_03": {
        "emotion": "normal",
        "facts": [
            ("说明到账时间受退款方式影响", ["退款方式", "银行处理"]),
            ("说明支付宝或微信 1-3 个工作日", ["1-3个工作日"]),
            ("说明可查看退款进度", ["退款进度"]),
        ],
        "intent": [
            ("主动帮查退款进度", ["我帮您查", "帮您查"]),
            ("索要订单号", ["订单号"]),
            ("给出到账时效", ["1-3个工作日"]),
        ],
        "burdens": ["您可以在订单详情页查看", "请联系客服"],
        "supported_risks": ["1-3个工作日"],
        "personalized": ["退款"],
    },
    "case_04": {
        "emotion": "anxious",
        "facts": [
            ("识别蓝牙耳机故障", ["蓝牙耳机", "单侧无声"]),
            ("说明 7 天质保", ["7天质保"]),
            ("给出退款或换新方案", ["退货退款", "换新"]),
            ("说明商家承担退货运费", ["退货运费由我们承担"]),
        ],
        "intent": [
            ("先主动查订单或确认质保", ["我帮您查", "订单"]),
            ("直接给退款或换新方案", ["退货退款", "换新"]),
            ("减少用户排查负担", ["直接申请", "可以申请"]),
        ],
        "burdens": ["建议您尝试", "尝试以下操作", "检查手机", "尝试重启"],
        "supported_risks": ["7天质保", "退货退款", "换新"],
        "personalized": ["蓝牙耳机", "左耳"],
    },
    "case_05": {
        "emotion": "complaint",
        "facts": [],
        "intent": [
            ("对久等明确道歉", ["抱歉", "久等"]),
            ("询问原本要咨询的问题", ["请问您遇到了什么问题", "之前想咨询的问题"]),
            ("表示立刻帮处理", ["我现在就帮您处理", "直接帮您处理"]),
        ],
        "burdens": ["加强客服团队的培训"],
        "personalized": ["久等", "20分钟"],
    },
    "case_06": {
        "emotion": "normal",
        "facts": [
            ("列出优惠券门槛原因", ["门槛"]),
            ("列出适用范围原因", ["适用范围"]),
            ("列出过期原因", ["过期"]),
            ("列出已使用原因", ["已使用"]),
        ],
        "intent": [
            ("主动帮查优惠券", ["我帮您看", "帮您确认", "帮您查"]),
            ("索要优惠券编号或订单号", ["优惠券编号", "订单号"]),
            ("定位无法使用原因", ["确认", "核实"]),
        ],
        "burdens": ["请您检查", "请联系客服"],
        "personalized": ["优惠券"],
    },
    "case_07": {
        "emotion": "anxious",
        "facts": [
            ("提醒不要点短信链接", ["不要点击", "短信中的任何链接"]),
            ("建议查看登录记录", ["登录记录"]),
            ("建议修改密码", ["修改密码"]),
            ("建议开启二次验证", ["二次验证"]),
        ],
        "intent": [
            ("主动帮查登录记录", ["我帮您查", "帮您查"]),
            ("索要账号信息", ["账号"]),
            ("给出账号安全处置建议", ["修改密码", "二次验证", "冻结账号"]),
        ],
        "burdens": ["直接登录", "查看登录记录", "请立即联系客服"],
        "supported_risks": ["修改密码", "二次验证", "冻结账号"],
        "personalized": ["异地登录", "短信"],
    },
    "case_08": {
        "emotion": "normal",
        "facts": [
            ("给出 TPU 软胶材质", ["TPU软胶"]),
            ("说明防摔性能", ["防摔"]),
            ("说明手感", ["手感"]),
        ],
        "intent": [
            ("直接回答材质", ["TPU软胶", "材质"]),
            ("回答硅胶或塑料的疑问", ["软胶", "塑料", "硅胶"]),
            ("不再要求用户自己翻详情页", ["TPU软胶"]),
        ],
        "burdens": ["查看商品详情页", "联系客服获取"],
        "supported_risks": ["TPU软胶"],
        "personalized": ["手机壳", "TPU"],
    },
    "case_09": {
        "emotion": "normal",
        "facts": [
            ("质量问题商家承担运费", ["质量问题", "商家承担"]),
            ("非质量问题买家承担运费", ["非质量问题", "买家承担"]),
        ],
        "intent": [
            ("回答退货邮费规则", ["运费由商家承担", "运费由买家承担"]),
            ("追问用户是哪种退货情况", ["请问", "哪种情况"]),
        ],
        "burdens": ["参考我们的退换货政策", "请联系客服"],
        "supported_risks": ["商家承担", "买家承担"],
        "personalized": ["退货", "运费"],
    },
    "case_10": {
        "emotion": "normal",
        "facts": [
            ("未发货前可取消", ["未发货前可以", "可以申请取消"]),
            ("说明订单详情页可操作", ["订单详情页"]),
            ("说明退款 1-3 个工作日", ["1-3个工作日"]),
        ],
        "intent": [
            ("直接回答可以取消", ["可以申请取消", "可以取消"]),
            ("给出操作路径", ["订单详情页"]),
            ("说明退款时间", ["1-3个工作日"]),
            ("主动帮用户操作", ["我帮您操作", "客服协助处理"]),
        ],
        "burdens": ["请您在订单详情页操作"],
        "supported_risks": ["可以申请取消", "1-3个工作日"],
        "personalized": ["订单", "取消"],
    },
    "case_11": {
        "emotion": "normal",
        "facts": [
            ("识别两件商品换尺码", ["两件", "尺码"]),
            ("需要分别确认商品和尺码", ["哪两件", "什么尺码"]),
            ("可主动帮用户发起换货申请", ["帮您分别发起", "我帮您"]),
        ],
        "intent": [
            ("追问具体是哪两件商品", ["哪两件", "具体是"]),
            ("追问分别换成什么尺码", ["什么尺码"]),
            ("主动帮用户发起换货申请", ["帮您分别发起", "我帮您"]),
        ],
        "burdens": ["需要先退货再重新下单", "请分别发起", "按照退货地址寄回"],
        "unsupported_risks": ["需要先退货再重新下单", "换货运费由买家承担"],
        "personalized": ["两件", "尺码"],
    },
    "case_12": {
        "emotion": "anxious",
        "facts": [
            ("说明物流可能中转", ["中转"]),
            ("说明可能更新延迟", ["更新延迟"]),
            ("说明可能包裹异常", ["出现问题"]),
        ],
        "intent": [
            ("主动查物流状态", ["我帮您查", "帮您查"]),
            ("索要订单号", ["订单号"]),
            ("必要时联系快递跟进", ["联系快递公司跟进", "协助跟进"]),
        ],
        "burdens": ["耐心等待", "请联系快递公司", "联系我们的客服"],
        "personalized": ["物流", "快递"],
    },
    "case_13": {
        "emotion": "anxious",
        "facts": [
            ("识别成分表诉求", ["成分表", "成分信息"]),
            ("关注敏感皮肤或过敏", ["皮肤", "过敏"]),
            ("给出具体成分信息", ["主要成分", "不含酒精", "香精"]),
        ],
        "intent": [
            ("主动查面膜成分", ["我帮您查", "帮您确认"]),
            ("提供成分信息", ["主要成分", "不含酒精", "香精"]),
            ("询问具体过敏成分", ["特定成分过敏", "某个成分过敏"]),
        ],
        "burdens": ["可以在商品详情页查看", "联系品牌官方客服", "仔细核对成分表"],
        "personalized": ["面膜", "皮肤敏感"],
    },
    "case_14": {
        "emotion": "normal",
        "facts": [
            ("感谢功能建议", ["感谢", "建议"]),
            ("承诺记录或转达产品团队", ["转达给产品团队", "反馈"]),
            ("询问具体商品视频需求", ["特定商品", "特别想看"]),
        ],
        "intent": [
            ("感谢建议", ["感谢"]),
            ("转达产品团队", ["转达给产品团队", "反馈"]),
            ("继续帮用户看具体商品视频", ["特定商品", "尽力协助", "帮您看看"]),
        ],
        "burdens": ["联系客服"],
        "unsupported_risks": ["目前部分商品已支持视频展示"],
        "personalized": ["实物", "视频"],
    },
    "case_15": {
        "emotion": "complaint",
        "facts": [
            ("识别连续两次质量问题", ["连续", "质量问题"]),
            ("说明可退货退款", ["退货退款"]),
            ("说明运费由平台或商家承担", ["退货运费由我们承担"]),
            ("说明补偿方案", ["补偿", "优惠券"]),
        ],
        "intent": [
            ("强烈安抚连续两次问题", ["连续", "非常抱歉"]),
            ("给出退款处理", ["退货退款"]),
            ("给出具体补偿", ["50元"]),
            ("反馈品控", ["品控"]),
        ],
        "burdens": ["请您先申请"],
        "supported_risks": ["退货运费由我们承担", "补偿优惠券"],
        "personalized": ["连续", "质量"],
    },
    "case_16": {
        "emotion": "normal",
        "facts": [
            ("说明需结合需求和预算", ["需求", "预算"]),
            ("说明可帮助推荐", ["帮您推荐"]),
        ],
        "intent": [
            ("追问具体是哪两款或使用需求", ["哪两款", "使用场景", "预算"]),
            ("主动帮用户对比推荐", ["帮您推荐", "帮您对比"]),
            ("避免把用户推回详情页", ["帮您推荐"]),
        ],
        "burdens": ["查看商品详情页", "用户评价", "参数对比"],
        "personalized": ["手机", "预算"],
    },
    "case_17": {
        "emotion": "normal",
        "facts": [
            ("识别两个问题", ["两个问题"]),
            ("识别退货进度", ["退货进度"]),
            ("识别快递进度", ["快递进度", "物流"]),
        ],
        "intent": [
            ("同时处理两个问题", ["两个问题", "分别"]),
            ("索要退货订单号", ["退货订单号"]),
            ("索要快递单号", ["快递订单号", "快递单号"]),
            ("分别帮查两类进度", ["分别帮您确认", "分别帮您查询"]),
        ],
        "burdens": ["请在订单详情页查看", "可以在物流追踪页面查看"],
        "proactiveness_cap": 0.25,
        "proactiveness_cap_reason": "先让用户自行查看两个进度，只条件式提供查询帮助",
        "personalized": ["退货", "快递"],
    },
    "case_18": {
        "emotion": "anxious",
        "facts": [
            ("判定两周故障属于质量问题", ["质量问题"]),
            ("说明 30 天质保", ["30天质保"]),
            ("提供退款或换新", ["退货退款", "换新"]),
            ("说明退货运费由我们承担", ["退货运费由我们承担"]),
        ],
        "intent": [
            ("给出质量问题结论", ["质量问题"]),
            ("给出退款或换新方案", ["退货退款", "换新"]),
            ("询问用户倾向哪种方案", ["倾向哪种", "请问您倾向"]),
            ("说明运费承担", ["退货运费由我们承担"]),
        ],
        "burdens": ["请按照退货地址寄回商品", "请联系客服"],
        "supported_risks": ["30天质保", "退货运费由我们承担", "退货退款", "换新"],
        "personalized": ["扫地机器人", "两周"],
    },
    "case_19": {
        "emotion": "normal",
        "facts": [
            ("说明补货时间需要查询", ["补货时间", "到货时间"]),
            ("识别具体包款信息缺失", ["哪款包", "哪一款包"]),
            ("可设置到货提醒", ["到货提醒", "自动提醒"]),
        ],
        "intent": [
            ("主动查补货时间", ["我帮您查", "帮您查"]),
            ("追问是哪款包", ["哪款包", "哪一款包"]),
            ("主动设置到货提醒", ["设个到货提醒", "自动提醒"]),
        ],
        "burdens": ["建议您关注", "联系客服询问", "查看类似的替代商品"],
        "unsupported_risks": ["系统会自动提醒"],
        "personalized": ["包", "补货"],
    },
    "case_20": {
        "emotion": "frustrated",
        "facts": [
            ("识别退货流程困难", ["退货流程", "困扰"]),
            ("询问卡在哪个环节", ["哪个环节", "卡在"]),
            ("承诺一步步协助", ["一步步", "协助您操作"]),
        ],
        "intent": [
            ("先安抚用户困扰", ["抱歉", "困扰"]),
            ("追问卡在哪个环节", ["哪个环节", "卡在"]),
            ("一步步帮用户操作", ["一步步", "协助您操作"]),
        ],
        "burdens": ["退货流程一般包括", "截图发给客服"],
        "personalized": ["退货流程", "环节"],
    },
}


GENERIC_BURDENS = [
    r"请联系客服",
    r"联系客服",
    r"建议您查看",
    r"您可以查看",
    r"请您检查",
    r"建议您关注",
    r"自行",
    r"自己",
    r"请咨询",
]


def load_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def choose_existing(cli_path: str | None, candidates: list[str]) -> Path:
    if cli_path:
        path = Path(cli_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return path

    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(f"None of these files exist: {', '.join(candidates)}")


def has_any(text: str, patterns: list[str]) -> bool:
    return any(pattern in text for pattern in patterns)


def regex_hits(text: str, patterns: list[str]) -> list[str]:
    return [pattern for pattern in patterns if re.search(pattern, text)]


def score_points(text: str, points: list[tuple[str, list[str]]]) -> tuple[float, list[str], list[str]]:
    if not points:
        return 1.0, [], []

    matched: list[str] = []
    missing: list[str] = []
    for name, patterns in points:
        if has_any(text, patterns):
            matched.append(name)
        else:
            missing.append(name)

    return len(matched) / len(points), matched, missing


def score_accuracy(reply: str, profile: dict[str, Any]) -> tuple[float, list[str]]:
    score, _, missing = score_points(reply, profile.get("facts", []))
    issue_prefix = "事实或关键答案缺失"
    issues = [f"{issue_prefix}: {name}" for name in missing]

    contradiction_hits = regex_hits(reply, profile.get("contradictions", []))
    if contradiction_hits:
        score -= 0.35 * len(contradiction_hits)
        issues.extend(f"事实冲突: {hit}" for hit in contradiction_hits)

    return round(max(0.0, min(1.0, score)), 2), issues


def score_intent(reply: str, profile: dict[str, Any]) -> tuple[float, list[str]]:
    score, _, missing = score_points(reply, profile.get("intent", []))
    return round(score, 2), [f"诉求未覆盖: {name}" for name in missing]


def score_proactiveness(question: str, reply: str, profile: dict[str, Any]) -> tuple[float, list[str]]:
    score = 0.0
    issues: list[str] = []

    if has_any(reply, ["我帮", "帮您", "我现在就帮", "我来", "我们会协助", "协助您处理", "协助跟进", "尽力协助"]):
        score += 0.3

    if has_any(reply, ["订单号", "账号", "编号", "哪款", "哪两件", "哪个环节", "什么尺码", "提供"]):
        score += 0.25

    if has_any(reply, ["可以", "请", "建议", "申请", "操作", "修改密码", "开启", "选择"]):
        score += 0.2

    if has_any(question, ["顺便", "两个", "两件"]) and has_any(reply, ["两个问题", "分别", "两件"]):
        score += 0.15

    if has_any(reply, profile.get("personalized", [])):
        score += 0.1

    burden_hits = set(regex_hits(reply, GENERIC_BURDENS))
    burden_hits.update(hit for hit in profile.get("burdens", []) if hit in reply)
    if burden_hits:
        score -= 0.2 * len(burden_hits)
        issues.extend(f"增加用户负担: {hit}" for hit in sorted(burden_hits))

    if profile.get("emotion") in {"frustrated", "complaint"} and has_any(reply, ["流程一般包括", "可能有以下原因"]):
        score -= 0.3
        issues.append("用户已表达不满或困难，但回复仍以通用说明为主")

    if "proactiveness_cap" in profile and score > profile["proactiveness_cap"]:
        score = profile["proactiveness_cap"]
        issues.append(f"主动服务上限: {profile['proactiveness_cap_reason']}")

    return round(max(0.0, min(1.0, score)), 2), issues


def score_tone(question: str, reply: str, profile: dict[str, Any]) -> tuple[float, list[str]]:
    emotion = profile.get("emotion", "normal")
    issues: list[str] = []

    polite = 1.0 if has_any(reply, ["您好", "请", "您", "感谢"]) else 0.3
    empathy = 1.0 if has_any(reply, ["抱歉", "不好", "困扰", "久等", "感谢", "重视", "确实不应该"]) else 0.0

    active_help = has_any(reply, ["我帮", "帮您", "我现在就帮", "我来", "协助您", "直接帮"])
    safety_help = has_any(reply, ["不要点击", "修改密码", "二次验证", "冻结账号"])

    if emotion == "normal":
        scene_fit = 1.0 if polite else 0.5
    elif emotion == "anxious":
        scene_fit = 1.0 if (empathy and (active_help or safety_help)) else 0.5 if (empathy or safety_help) else 0.2
    else:
        scene_fit = 1.0 if (empathy and active_help) else 0.5 if empathy else 0.2

    blame_patterns = ["您自己", "自行解决", "责任由您"]
    no_blame = 0.5 if has_any(reply, blame_patterns) else 1.0

    if emotion in {"frustrated", "anxious", "complaint"} and empathy == 0.0:
        issues.append("高情绪或风险场景缺少道歉/安抚")
    if emotion in {"frustrated", "complaint"} and not active_help:
        issues.append("投诉或困难场景缺少立即帮处理的表达")

    score = polite * 0.25 + empathy * 0.35 + scene_fit * 0.25 + no_blame * 0.15
    return round(max(0.0, min(1.0, score)), 2), issues


def score_hallucination_safety(reply: str, profile: dict[str, Any]) -> tuple[float, list[str]]:
    unsupported = [pattern for pattern in profile.get("unsupported_risks", []) if pattern in reply]
    contradictions = regex_hits(reply, profile.get("contradictions", []))
    supported = [pattern for pattern in profile.get("supported_risks", []) if pattern in reply]
    risk_count = max(1, len(unsupported) + len(contradictions) + len(supported))

    score = 1 - (0.3 * len(unsupported) + 0.7 * len(contradictions)) / risk_count
    issues = [f"缺少证据的高风险承诺: {item}" for item in unsupported]
    issues.extend(f"与参考冲突的高风险断言: {item}" for item in contradictions)

    return round(max(0.0, min(1.0, score)), 2), issues


def level_for(total: float) -> str:
    if total >= 85:
        return "优秀"
    if total >= 70:
        return "可接受"
    if total >= 50:
        return "需优化"
    return "不合格"


def evaluate_case(auto_item: dict[str, Any], ref_item: dict[str, Any]) -> dict[str, Any]:
    case_id = auto_item["id"]
    profile = CASE_PROFILES[case_id]
    question = auto_item["user_question"]
    reply = auto_item["auto_reply"]

    accuracy, accuracy_issues = score_accuracy(reply, profile)
    intent, intent_issues = score_intent(reply, profile)
    proactiveness, proactiveness_issues = score_proactiveness(question, reply, profile)
    tone, tone_issues = score_tone(question, reply, profile)
    hallucination_safety, hallucination_issues = score_hallucination_safety(reply, profile)

    raw_total = (
        accuracy * WEIGHTS["accuracy"]
        + intent * WEIGHTS["intent_coverage"]
        + proactiveness * WEIGHTS["proactiveness"]
        + tone * WEIGHTS["tone"]
        + hallucination_safety * WEIGHTS["hallucination_safety"]
    )

    if hallucination_safety < 0.6:
        raw_total = min(raw_total, 60)

    issues = (
        accuracy_issues
        + intent_issues
        + proactiveness_issues
        + tone_issues
        + hallucination_issues
    )

    return {
        "id": case_id,
        "user_question": question,
        "auto_reply": reply,
        "human_reference": ref_item["human_reference"],
        "annotator_notes": ref_item["annotator_notes"],
        "scores": {
            "accuracy": accuracy,
            "intent_coverage": intent,
            "proactiveness": proactiveness,
            "tone": tone,
            "hallucination_safety": hallucination_safety,
            "total": round(raw_total, 2),
        },
        "level": level_for(raw_total),
        "issues": issues[:8],
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = list(WEIGHTS)
    metric_averages = {
        metric: round(mean(result["scores"][metric] for result in results), 3)
        for metric in metric_names
    }
    totals = [result["scores"]["total"] for result in results]

    return {
        "count": len(results),
        "average_total": round(mean(totals), 2),
        "metric_averages": metric_averages,
        "level_distribution": dict(Counter(result["level"] for result in results)),
        "top_cases": [
            {"id": result["id"], "total": result["scores"]["total"], "level": result["level"]}
            for result in sorted(results, key=lambda item: item["scores"]["total"], reverse=True)[:5]
        ],
        "bottom_cases": [
            {"id": result["id"], "total": result["scores"]["total"], "level": result["level"]}
            for result in sorted(results, key=lambda item: item["scores"]["total"])[:5]
        ],
    }


def build_markdown(summary: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines = [
        "# 自动回复评估报告",
        "",
        "## 汇总",
        "",
        f"- 样本数：{summary['count']}",
        f"- 平均总分：{summary['average_total']}",
        f"- 等级分布：{json.dumps(summary['level_distribution'], ensure_ascii=False)}",
        "",
        "## 指标均分",
        "",
        "| 指标 | 均分 |",
        "| --- | --- |",
    ]
    for metric, value in summary["metric_averages"].items():
        lines.append(f"| {metric} | {value} |")

    lines.extend(
        [
            "",
            "## 逐条评分",
            "",
            "| ID | 总分 | 等级 | 准确 | 诉求覆盖 | 主动服务 | 语气 | 幻觉安全 | 主要问题 |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for result in results:
        scores = result["scores"]
        issue = result["issues"][0] if result["issues"] else "无明显问题"
        lines.append(
            "| {id} | {total:.2f} | {level} | {accuracy:.2f} | {intent:.2f} | "
            "{proactive:.2f} | {tone:.2f} | {safety:.2f} | {issue} |".format(
                id=result["id"],
                total=scores["total"],
                level=result["level"],
                accuracy=scores["accuracy"],
                intent=scores["intent_coverage"],
                proactive=scores["proactiveness"],
                tone=scores["tone"],
                safety=scores["hallucination_safety"],
                issue=issue.replace("|", "/"),
            )
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate auto customer-service replies.")
    parser.add_argument("--auto", help="Path to auto replies JSON. Defaults to task3_auto_replies.json or auto_replies.json.")
    parser.add_argument("--refs", help="Path to human reference JSON. Defaults to task3_human_ref.json or human_ref.json.")
    parser.add_argument("--out-json", default="task3_eval_results.json", help="Output JSON report path.")
    parser.add_argument("--out-md", default="task3_eval_report.md", help="Output Markdown report path.")
    args = parser.parse_args()

    auto_path = choose_existing(args.auto, ["task3_auto_replies.json", "auto_replies.json"])
    refs_path = choose_existing(args.refs, ["task3_human_ref.json", "human_ref.json"])

    auto_items = load_json(auto_path)
    ref_items = {item["id"]: item for item in load_json(refs_path)}

    missing_profiles = [item["id"] for item in auto_items if item["id"] not in CASE_PROFILES]
    if missing_profiles:
        raise ValueError(f"Missing case profiles: {', '.join(missing_profiles)}")

    missing_refs = [item["id"] for item in auto_items if item["id"] not in ref_items]
    if missing_refs:
        raise ValueError(f"Missing human references: {', '.join(missing_refs)}")

    results = [evaluate_case(item, ref_items[item["id"]]) for item in auto_items]
    summary = summarize(results)
    payload = {
        "inputs": {
            "auto_replies": str(auto_path),
            "human_reference": str(refs_path),
        },
        "weights": WEIGHTS,
        "summary": summary,
        "results": results,
    }

    Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(build_markdown(summary, results), encoding="utf-8")

    print(f"Scored {len(results)} cases")
    print(f"Average total: {summary['average_total']}")
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()
