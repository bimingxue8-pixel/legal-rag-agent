"""
三个确定性法律计算 / 查询工具（与知识库 notebook 中新增的工具保持一致）。

这些工具有两重用处：
1. 作为 ReActAgent 的 FunctionTool 接入（真实模式，自然语言路由）；
2. 由前端「工具箱」通过 POST /api/tool 直接调用（即时、确定性、无需 LLM）。

TOOL_FUNCS : 名称 -> 可调用函数（供后端执行）。
TOOL_META  : 名称 -> 可序列化元信息（供前端动态渲染表单，不含函数本身）。
"""
from datetime import date


def calculate_work_years(start_date: str, end_date: str) -> str:
    """计算劳动者的工作年限（按整月折算）。"""
    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        if end < start:
            return "错误：结束日期不能早于入职日期"
        years = end.year - start.year
        months = end.month - start.month
        if end.day < start.day:
            months -= 1
        if months < 0:
            years -= 1
            months += 12
        return f"工作时间为 {years} 年 {months} 个月"
    except ValueError:
        return "日期格式错误，请使用 YYYY-MM-DD"


def calculate_overtime_pay(monthly_salary: float, overtime_hours: float, overtime_type: str) -> str:
    """计算标准工时制下的加班工资估算。"""
    if monthly_salary <= 0 or overtime_hours < 0:
        return "输入参数不合法"
    rates = {"workday": 1.5, "restday": 2, "holiday": 3}
    if overtime_type not in rates:
        return "加班类型错误"
    hourly_salary = monthly_salary / 21.75 / 8
    amount = hourly_salary * overtime_hours * rates[overtime_type]
    return (
        f"小时工资基数：{hourly_salary:.2f}元\n"
        f"加班时数：{overtime_hours}小时\n"
        f"适用计算倍数：{rates[overtime_type]}倍\n"
        f"估算加班工资：{amount:.2f}元\n"
        "注意：该结果是按输入工资基数和标准工时制进行的估算，"
        "实际金额还需核实适用的工资计算基数、工时制度及补休情况。"
    )


minimum_wage_data = {
    "江苏": {
        "2026-01-01": {
            "一类地区": {"monthly": 2660, "hourly": 25},
            "二类地区": {"monthly": 2430, "hourly": 23},
            "三类地区": {"monthly": 2180, "hourly": 21},
        }
    }
}


def query_minimum_wage(province: str, category: str) -> str:
    """查询指定省份和地区类别的最低工资标准。"""
    try:
        data = minimum_wage_data[province]["2026-01-01"]
        result = data[category]
        return (
            f"{province}{category}：\n"
            f"月最低工资：{result['monthly']}元\n"
            f"小时最低工资：{result['hourly']}元\n"
            "数据生效日期：2026-01-01"
        )
    except KeyError:
        return "未找到对应地区或工资标准，请核验政策数据库。"


# 名称 -> 可调用函数（供后端执行）
TOOL_FUNCS = {
    "calculate_work_years": calculate_work_years,
    "calculate_overtime_pay": calculate_overtime_pay,
    "query_minimum_wage": query_minimum_wage,
}

# 名称 -> 可序列化元信息（供前端动态渲染表单）
# params 中 type 支持：date / number / text / select
TOOL_META = {
    "calculate_work_years": {
        "label": "工作年限计算",
        "description": "根据入职日期与截止日期，按整月折算工作年限。",
        "params": {
            "start_date": {"type": "date", "label": "入职日期", "placeholder": "YYYY-MM-DD"},
            "end_date": {"type": "date", "label": "截止日期", "placeholder": "YYYY-MM-DD"},
        },
    },
    "calculate_overtime_pay": {
        "label": "加班工资计算",
        "description": "按标准工时制估算加班工资（日工资基数 = 月薪 ÷ 21.75 ÷ 8）。",
        "params": {
            "monthly_salary": {"type": "number", "label": "月工资(元)", "placeholder": "如 8000", "min": 0},
            "overtime_hours": {"type": "number", "label": "加班时数", "placeholder": "如 10", "min": 0},
            "overtime_type": {
                "type": "select",
                "label": "加班类型",
                "options": [
                    {"value": "workday", "label": "工作日延时加班(1.5倍)"},
                    {"value": "restday", "label": "休息日加班(2倍)"},
                    {"value": "holiday", "label": "法定节假日加班(3倍)"},
                ],
            },
        },
    },
    "query_minimum_wage": {
        "label": "最低工资标准查询",
        "description": "查询指定省份与地区类别的最低工资标准（当前库含：江苏 2026-01-01）。",
        "params": {
            "province": {"type": "text", "label": "省份", "default": "江苏", "placeholder": "江苏"},
            "category": {
                "type": "select",
                "label": "地区类别",
                "options": [
                    {"value": "一类地区", "label": "一类地区"},
                    {"value": "二类地区", "label": "二类地区"},
                    {"value": "三类地区", "label": "三类地区"},
                ],
            },
        },
    },
}
