"""
Hypothesis Stress Test Agent: reviews the final investment recommendation.
投资假设压力测试 Agent：审查 summary_agent 已生成投资建议背后的关键隐含假设。
"""
import os
import time
from typing import Dict, Any

from dotenv import load_dotenv
from src.utils.chat_model import create_chat_model

from src.utils.state_definition import AgentState
from src.utils.logging_config import setup_logger, ERROR_ICON, SUCCESS_ICON, WAIT_ICON
from src.utils.execution_logger import get_execution_logger


load_dotenv(override=False)

logger = setup_logger(__name__)


async def hypothesis_stress_test_agent(state: AgentState) -> Dict[str, Any]:
    """
    审查 summary_agent 的最终报告，不重新做股票分析，也不重新生成总结报告。

    输出会作为独立字段保存，并作为附录追加到原报告文件中，便于投资者看到
    哪些投资结论依赖脆弱假设、哪些反证可能改变最终建议。
    """
    logger.info(f"{WAIT_ICON} HypothesisStressTestAgent: Starting stress test.")

    execution_logger = get_execution_logger()
    agent_name = "hypothesis_stress_test_agent"

    current_data = state.get("data", {})
    current_messages = state.get("messages", [])
    current_metadata = state.get("metadata", {})

    user_query = current_data.get("query", "")
    final_report = current_data.get("final_report", "")
    report_path = current_data.get("report_path")
    stock_code = current_data.get("stock_code", "Unknown Stock")
    company_name = current_data.get("company_name", "Unknown Company")

    execution_logger.log_agent_start(agent_name, {
        "user_query": user_query,
        "stock_code": stock_code,
        "company_name": company_name,
        "has_final_report": bool(final_report),
        "report_path": report_path,
        "input_data_keys": list(current_data.keys())
    })

    agent_start_time = time.time()

    if not final_report:
        error_message = "Final report is missing; cannot stress test recommendation."
        logger.error(f"{ERROR_ICON} HypothesisStressTestAgent: {error_message}")
        current_data["hypothesis_stress_test_error"] = error_message
        current_metadata["hypothesis_stress_test_agent_error"] = error_message
        execution_logger.log_agent_complete(
            agent_name, current_data, time.time() - agent_start_time, False, error_message)
        return {
            "data": current_data,
            "messages": current_messages,
            "metadata": current_metadata
        }

    try:
        api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        model_name = os.getenv("OPENAI_COMPATIBLE_MODEL")

        if not all([api_key, base_url, model_name]):
            error_message = "Missing OpenAI compatible environment variables."
            logger.error(f"{ERROR_ICON} HypothesisStressTestAgent: {error_message}")
            current_data["hypothesis_stress_test_error"] = error_message
            current_metadata["hypothesis_stress_test_agent_error"] = error_message
            execution_logger.log_agent_complete(
                agent_name, current_data, time.time() - agent_start_time, False, error_message)
            return {
                "data": current_data,
                "messages": current_messages,
                "metadata": current_metadata
            }

        fundamental_analysis = current_data.get("fundamental_analysis", "Not available")
        technical_analysis = current_data.get("technical_analysis", "Not available")
        value_analysis = current_data.get("value_analysis", "Not available")
        news_analysis = current_data.get("news_analysis", "Not available")
        current_time_info = current_data.get("current_time_info", "未知时间")
        current_date = current_data.get("current_date", "未知日期")

        system_prompt = f"""
你是一个投资委员会中的风险审查员，任务是对已经生成的投资建议做“假设压力测试”。

当前实际时间：{current_time_info}
分析基准日期：{current_date}

你的职责边界：
- 不重新分析股票，不生成第二份综合报告。
- 不重复 summary_agent 已经写过的公司介绍、基本面、技术面、估值或新闻分析。
- 只审查最终投资建议背后的关键隐含假设。
- 找出这些假设的脆弱点、反证信号、数据缺口和可能导致建议被修正的条件。
- 如果原建议过度自信、依据不足或与前置分析冲突，要明确指出。
- 审查累计/单季、合并净利润/归母净利润、TTM/报告期口径是否混用。6月30日数据默认是H1累计，不能直接称Q2单季；单季值必须由同口径累计值相减。
- 对任何年化利润、EPS、估值区间和预计跌幅复核算术。H1累计值简单年化最多乘2；算不清或口径不一致时必须删除精确区间并标注数据不足。
- 立案不等于违法认定；风险警示、财务重述和投资者索赔必须写为取决于监管结论、交易所规则和司法认定的条件性后果，不得断言必然发生。
- 核对公司、子公司、联营企业及合并范围的主体关系和生效日期。已发生的出表不能写成未来情景，不同主体利润不能混用。
- 压力场景可以描述方向，不得凭“同类案例”等模糊依据虚构精确折价率、目标价、跌幅或清算价值。

输出必须是纯 Markdown，使用以下固定结构：

## 投资假设压力测试

### 结论先行
[用 3-5 句话说明原投资建议是否稳健，是否需要下调/上调信心，是否需要修正建议。]

### 关键隐含假设
[列出 4-7 条假设。每条包含：假设内容、支撑依据、脆弱性评级：低/中/高。]

### 主要反证与压力场景
[列出可能推翻或削弱原建议的反证。每条包含：反证/场景、会影响报告中的哪部分结论、触发后建议如何变化。]

### 数据缺口与可信度折扣
[说明哪些关键数据缺失、过时或未经工具验证，并给最终建议打可信度折扣：低/中/高。]

### 建议修正
[明确给出是否修正原投资建议。只能使用以下之一：维持、维持但降低信心、上调、下调、暂不采纳。说明原因。]

请保持审查口吻，直接、克制、以反证为中心。
"""

        user_prompt = f"""
请对以下 summary_agent 已生成的投资报告做投资假设压力测试。

原始用户问题：
{user_query}

股票：
{company_name} ({stock_code})

summary_agent 最终报告：
{final_report}

前置专项分析片段仅用于检查一致性和数据缺口，不要重写这些分析：

FUNDAMENTAL ANALYSIS:
{fundamental_analysis}

TECHNICAL ANALYSIS:
{technical_analysis}

VALUE ANALYSIS:
{value_analysis}

NEWS ANALYSIS:
{news_analysis}
"""

        model_config = {
            "model": model_name,
            "temperature": 0.2,
            "max_tokens": 2500,
            "api_base": base_url
        }

        logger.info(
            f"{WAIT_ICON} HypothesisStressTestAgent: Creating ChatOpenAI with model {model_name}")
        llm = create_chat_model(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.2,
            max_tokens=2500
        )

        llm_start_time = time.time()
        llm_message = await llm.ainvoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        stress_test_report = llm_message.content.replace(
            "```markdown", "").replace("```", "").strip()
        llm_execution_time = time.time() - llm_start_time

        execution_logger.log_llm_interaction(
            agent_name=agent_name,
            interaction_type="hypothesis_stress_test",
            input_messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            output_content=stress_test_report,
            model_config=model_config,
            execution_time=llm_execution_time
        )

        updated_final_report = final_report.rstrip()
        if stress_test_report:
            updated_final_report = f"{updated_final_report}\n\n---\n\n{stress_test_report}\n"

        if report_path:
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(updated_final_report)
            logger.info(
                f"{SUCCESS_ICON} HypothesisStressTestAgent: Appended stress test to {report_path}")

        current_data["hypothesis_stress_test"] = stress_test_report
        current_data["final_report"] = updated_final_report
        current_metadata["hypothesis_stress_test_agent_executed"] = True
        current_metadata["hypothesis_stress_test_agent_timestamp"] = str(time.time())
        current_metadata["hypothesis_stress_test_agent_execution_time"] = (
            f"{time.time() - agent_start_time:.2f} seconds")

        updated_messages = current_messages + [
            {"role": "assistant", "content": "投资假设压力测试已完成"}
        ]

        total_execution_time = time.time() - agent_start_time
        execution_logger.log_agent_complete(agent_name, {
            "stress_test_length": len(stress_test_report),
            "stress_test_preview": stress_test_report[:500],
            "report_path": report_path,
            "llm_execution_time": llm_execution_time,
            "total_execution_time": total_execution_time
        }, total_execution_time, True)

        return {
            "data": current_data,
            "messages": updated_messages,
            "metadata": current_metadata
        }

    except Exception as e:
        logger.error(
            f"{ERROR_ICON} HypothesisStressTestAgent: Error during stress test: {e}",
            exc_info=True)
        current_data["hypothesis_stress_test_error"] = f"Error during stress test: {e}"
        current_metadata["hypothesis_stress_test_agent_error"] = str(e)
        execution_logger.log_agent_complete(
            agent_name, current_data, time.time() - agent_start_time, False, str(e))

        return {
            "data": current_data,
            "messages": current_messages,
            "metadata": current_metadata
        }
