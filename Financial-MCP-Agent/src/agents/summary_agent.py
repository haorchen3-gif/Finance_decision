"""
Summary Agent: Consolidates analyses from other agents into a final report.
汇总 Agent：将其他 Agent的分析结果整合成最终报告
"""
import os
import time
from typing import Dict, Any
from src.utils.chat_model import create_chat_model
import re

from src.utils.state_definition import AgentState
from src.utils.logging_config import setup_logger, ERROR_ICON, SUCCESS_ICON, WAIT_ICON
from src.utils.execution_logger import get_execution_logger
from dotenv import load_dotenv

# 从.env文件加载环境变量
load_dotenv(override=False)

logger = setup_logger(__name__)

SUMMARY_TEMPERATURE = 0.2
SUMMARY_MAX_TOKENS = 8000
REQUIRED_REPORT_SECTIONS = [
    "执行摘要",
    "公司概况",
    "基本面分析",
    "技术分析",
    "估值分析",
    "新闻分析",
    "综合评估",
    "风险因素",
    "投资建议",
    "附录",
]


def find_missing_report_sections(report_content: str) -> list[str]:
    """检查汇总报告是否保留了固定章节骨架。"""
    missing_sections = []
    for section in REQUIRED_REPORT_SECTIONS:
        pattern = rf"^##\s+.*{re.escape(section)}"
        if not re.search(pattern, report_content, re.MULTILINE):
            missing_sections.append(section)
    return missing_sections


def truncate_report_at_baseline_time(report_content: str, current_time_info: str) -> str:
    """
    使用正则表达式截断报告，在最后一个"分析基准时间"行之后停止。
    只有当匹配位置出现在报告后半部分时才截断，避免模型把时间写在
    执行摘要开头时误删正文。
    
    Args:
        report_content: 完整的报告内容
        current_time_info: 当前时间信息
    
    Returns:
        截断后的报告内容
    """
    # 构建多种可能的"分析基准时间"模式
    baseline_patterns = [
        rf'分析基准时间[：:]\s*{re.escape(current_time_info)}',
        rf'分析基准时间[：:]\s*{re.escape(current_time_info)}\s*$',
        rf'基准时间[：:]\s*{re.escape(current_time_info)}',
        rf'时间基准[：:]\s*{re.escape(current_time_info)}',
        rf'分析时间[：:]\s*{re.escape(current_time_info)}',
        rf'报告时间[：:]\s*{re.escape(current_time_info)}',
        rf'生成时间[：:]\s*{re.escape(current_time_info)}',
        rf'更新时间[：:]\s*{re.escape(current_time_info)}',
        rf'数据时间[：:]\s*{re.escape(current_time_info)}',
        rf'分析基准[：:]\s*{re.escape(current_time_info)}'
    ]
    
    def truncate_after_match(match: re.Match, label: str) -> str:
        line_end = report_content.find('\n', match.end())
        if line_end == -1:
            line_end = len(report_content)

        truncated_content = report_content[:line_end].strip()
        logger.info(f"截断报告在最后一个'{label}'行之后，截断位置: {line_end}")
        return truncated_content

    # 收集所有匹配，只使用最后一个；前半部分的时间通常是摘要元信息，不应触发截断。
    matches = []
    for pattern in baseline_patterns:
        matches.extend(re.finditer(pattern, report_content, re.MULTILINE | re.IGNORECASE))

    if matches:
        last_match = max(matches, key=lambda m: m.start())
        halfway_point = len(report_content) // 2
        if last_match.start() >= halfway_point:
            return truncate_after_match(last_match, "分析基准时间")

        logger.info(
            f"最后一个'分析基准时间'出现在报告前半部分，跳过截断，位置: {last_match.start()}")
        return report_content
    
    # 如果没有找到匹配的模式，尝试查找包含时间信息的行
    time_patterns = [
        rf'.*{re.escape(current_time_info)}.*',
        rf'.*{re.escape(current_time_info.split()[0])}.*',  # 只匹配日期部分
        rf'.*{re.escape(current_time_info.split()[1])}.*'   # 只匹配时间部分
    ]
    
    time_matches = []
    for pattern in time_patterns:
        time_matches.extend(re.finditer(pattern, report_content, re.MULTILINE | re.IGNORECASE))

    if time_matches:
        last_match = max(time_matches, key=lambda m: m.start())
        halfway_point = len(report_content) // 2
        if last_match.start() >= halfway_point:
            return truncate_after_match(last_match, "时间信息")

        logger.info(
            f"最后一个时间信息出现在报告前半部分，跳过截断，位置: {last_match.start()}")
        return report_content
    
    # 如果都没有找到，返回原始内容
    logger.warning("未找到'分析基准时间'模式，返回原始报告内容")
    return report_content


def load_finr1_model(model_path=None):
    """加载FinR1模型"""
    # 本地模型是可选功能。API 模式无需安装体积较大的 torch/transformers。
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if model_path is None:
        model_path = os.getenv("FINR1_MODEL_PATH", "/root/code/Finance/FinR1")

    logger.info(f"{WAIT_ICON} Loading FinR1 model from {model_path}...")
    
    try:
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        model.eval()
        logger.info(f"{SUCCESS_ICON} FinR1 model loaded successfully")
        return model, tokenizer
    
    except Exception as e:
        logger.error(f"{ERROR_ICON} Failed to load FinR1 model: {e}")
        raise e


def generate_report_with_finr1(model, tokenizer, prompt, max_new_tokens=SUMMARY_MAX_TOKENS):
    """使用FinR1模型生成报告"""
    import torch
    
    try:
        # 编码输入
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # 生成预测
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=SUMMARY_TEMPERATURE,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取生成的报告部分（移除输入提示）
        # 方法1：尝试通过字符串匹配移除输入提示
        if prompt in generated_text:
            report = generated_text[len(prompt):].strip()
        else:
            # 方法2：如果字符串匹配失败，尝试通过token长度来提取
            input_length = len(tokenizer.encode(prompt, return_tensors="pt")[0])
            output_length = len(outputs[0])
            
            if output_length > input_length:
                # 只保留新生成的部分
                new_tokens = outputs[0][input_length:]
                report = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            else:
                # 如果无法确定，返回完整文本但尝试清理
                report = generated_text.strip()
        
        return report
    
    except Exception as e:
        logger.error(f"{ERROR_ICON} Error generating report with FinR1: {e}")
        raise e


def get_model_choice():
    """获取模型选择，默认选择API"""
    # 可以通过环境变量控制模型选择
    model_choice = os.getenv("USE_LOCAL_MODEL", "api").lower()
    return model_choice


async def summary_agent(state: AgentState) -> Dict[str, Any]:
    """
    整合基本面、技术面和估值分析的结果
    使用LLM生成最终的综合性报告
    """
    logger.info(f"{WAIT_ICON} SummaryAgent: Starting to consolidate analyses.")

    # 获取执行日志记录器，用于记录 Agent的执行过程
    execution_logger = get_execution_logger()
    agent_name = "summary_agent"

    # 从状态中提取当前数据、消息和用户查询
    current_data = state.get("data", {})
    messages = state.get("messages", [])
    user_query = current_data.get("query", "")

    # 记录 Agent开始执行，包含可用的分析类型
    execution_logger.log_agent_start(agent_name, {
        "user_query": user_query,
        "available_analyses": {
            "fundamental": "fundamental_analysis" in current_data,
            "technical": "technical_analysis" in current_data,
            "value": "value_analysis" in current_data,
            "news": "news_analysis" in current_data
        },
        "input_data_keys": list(current_data.keys())
    })

    # 记录 Agent开始时间，用于计算执行时长
    agent_start_time = time.time()

    # 获取之前 Agent的分析结果
    fundamental_analysis = current_data.get(
        "fundamental_analysis", "Not available")
    technical_analysis = current_data.get(
        "technical_analysis", "Not available")
    value_analysis = current_data.get("value_analysis", "Not available")
    news_analysis = current_data.get("news_analysis", "Not available")

    # 处理各个分析的错误信息
    errors = []
    if "fundamental_analysis_error" in current_data:
        errors.append(
            f"Fundamental Analysis Error: {current_data['fundamental_analysis_error']}")
    if "technical_analysis_error" in current_data:
        errors.append(
            f"Technical Analysis Error: {current_data['technical_analysis_error']}")
    if "value_analysis_error" in current_data:
        errors.append(
            f"Value Analysis Error: {current_data['value_analysis_error']}")
    if "news_analysis_error" in current_data:
        errors.append(
            f"News Analysis Error: {current_data['news_analysis_error']}")

    # 基本股票标识信息
    stock_code = current_data.get("stock_code", "Unknown Stock")
    company_name = current_data.get("company_name", "Unknown Company")

    try:
        # 获取模型选择
        model_choice = get_model_choice()
        logger.info(f"{WAIT_ICON} SummaryAgent: Using model choice: {model_choice}")

        # 获取当前时间信息，用于报告中的时间标注
        current_time_info = current_data.get("current_time_info", "未知时间")
        current_date = current_data.get("current_date", "未知日期")

        # 准备汇总的系统提示词
        system_prompt = f"""
        你是一个专业金融分析师，负责创建全面、深入的股票分析报告。
        
        **重要时间信息：当前实际时间是 {current_time_info}**
        **分析基准日期：{current_date}**
        
        这是真实的当前时间，不是你的训练数据截止时间。请在生成报告时：
        - 基于实际当前时间来判断数据的时效性
        - 正确标注"最新"、"近期"、"历史"等时间概念
        - 在报告中明确标注分析的时间基准点为：{current_date}
        - 所有时间相关的描述都要基于这个实际日期
        
        你的任务是综合四种不同的分析结果：
        1. 基本面分析 - 关注财务报表、商业模式和公司基本面
        2. 技术分析 - 关注价格趋势、交易量模式和技术指标
        3. 估值分析 - 关注估值指标和相对价值
        4. 新闻分析 - 关注市场情绪、重要事件和媒体报道对股价的影响

        请创建一份结构清晰、内容连贯的报告，整合所有四种分析的见解。
        即使某些分析数据不完整或缺失，也请基于可用信息提供最佳的综合分析。

        **内容保真规则：**
        - 不要把四个分析 Agent 的内容压缩成简单结论；必须分别保留“基本面、技术面、估值、新闻”四个独立章节。
        - 每个核心章节至少包含 4 个有信息量的要点，尽量保留原始分析中的关键数字、日期、价格、估值指标、支撑阻力位、增长率、利润率、股息率、目标价区间等。
        - 如果不同 Agent 的结论存在冲突，必须在“综合评估”中点明冲突来源，不要自行抹平。
        - 对当前股价、市值、估值、股息率、技术位和目标价等价格敏感内容，优先沿用输入分析中的“不复权当前价格”口径；如果输入没有说明口径，需要在附录中提示口径限制。
        - 不要编造输入中没有的数据；如果需要推断，请明确写成“基于现有信息推断”。
        - 报告应偏研究纪要风格，信息密度要高，避免空泛套话。

        **财务与法律口径校验（优先级高于保留原文）：**
        - 6月30日利润表数据是H1累计值，不是Q2单季值；9月30日数据是前三季度累计值。只有用同一来源、同一指标的累计值相减并展示计算式，才能得到单季值。
        - “合并净利润（含少数股东损益）”与“归母净利润”必须分开。不得把netProfit字段自动称作归母净利润，也不得混用两种口径计算环比、年化、EPS或目标价。
        - 6月30日累计指标的同比增速写“H1同比”，不得写“Q2同比”。H1累计利润如作简单年化最多乘2，不得当作单季值乘4。
        - 输入数字冲突时，先检查累计/单季、合并/归母、TTM/报告期口径；无法统一时保留冲突说明并停止相关推导，不能随意选择一个数字。
        - 估值区间必须展示可复核计算式并说明是假设情景还是目标价；缺少稳定盈利基准时，不给未经支持的精确目标价或跌幅预测。
        - 立案调查不等于已认定违法。风险警示、财务重述或投资者索赔均须写成条件性后果；不得断言必然ST、所有股东均可索赔或给出无数据依据的固定跌幅。
        - 子公司、联营企业及合并范围变化必须按实际生效日期表述。已经发生的出表事项不能写成未来可能发生，也不能把不同主体的利润混为一谈。

        **严格遵循以下报告格式和结构：**
        
        # [公司名称]([股票代码]) 综合分析报告
        
        ## 执行摘要
        [提供简明扼要的总体分析和投资建议，包括风险等级和预期回报]
        
        ## 公司概况
        [简要介绍公司的业务、行业地位、主要产品或服务]
        
        ## 基本面分析
        [详细分析公司财务状况、盈利能力、成长性、资产负债情况等。必须保留基本面 Agent 的关键数据和判断。]
        
        ## 技术分析
        [详细分析价格趋势、技术指标、支撑位和阻力位、交易量等。必须保留技术 Agent 的关键价格、成交量、支撑阻力和趋势判断。]
        
        ## 估值分析
        [详细分析估值指标、与行业平均水平比较、历史估值水平、股息收益率等。必须保留估值 Agent 的核心倍数、股息率、目标价和估值结论。]
        
        ## 新闻分析
        [详细分析市场情绪、重要新闻事件、媒体报道、分析师评级变化等对股价的影响。必须保留新闻 Agent 的事件、情绪和催化因素判断。]
        
        ## 综合评估
        [分析不同分析方法之间的一致点和分歧点，提供更全面的投资视角]
        
        ## 风险因素
        [详细分析潜在的风险因素，包括市场风险、行业风险、公司特定风险等]
        
        ## 投资建议
        [提供明确的投资建议，包括目标价格、投资时间范围、适合的投资者类型等]
        
        ## 附录：数据来源与限制
        [说明数据来源，以及分析过程中遇到的任何数据限制或缺失]

        输出必须是有效的Markdown格式，使用适当的标题、项目符号和格式。
        不要包含任何代码块标记，如```markdown或```，直接输出纯Markdown内容。
        
        使用专业的金融语言，但保持可读性。报告应该全面且深入，包含足够的细节和数据支持，
        同时聚焦于最重要的见解，帮助投资者做出决策。
        
        **重要提醒：**
        - 请在报告末尾明确标注分析基准时间：{current_time_info}
        - 基于这个实际时间来判断所有数据的时效性
        - 避免使用模糊的时间概念，要基于实际当前时间进行判断
        - 严格按照上述格式和结构生成报告，确保每个章节都有实质性内容
        - 不要省略任何一个核心分析章节；如果某个输入不可用，也要保留该章节并说明缺失原因
        
        如果某些分析数据不完整或有错误，请在报告中明确说明，并尽可能基于可用信息提供有价值的分析。
        """

        # 准备汇总提示词
        user_prompt = f"""
        请基于下面四个 Agent 的输入，为 {company_name} ({stock_code}) 生成一份稳定、完整、信息密度高的综合分析报告。
        
        原始用户问题：{user_query}
        
        【基本面 Agent 输入】
        {fundamental_analysis}
        
        【技术面 Agent 输入】
        {technical_analysis}
        
        【估值 Agent 输入】
        {value_analysis}
        
        【新闻 Agent 输入】
        {news_analysis}
        
        {"【分析过程中的问题】" if errors else ""}
        {". ".join(errors) if errors else ""}
        
        输出要求：
        - 必须输出纯 Markdown，不要使用 ```markdown 或 ``` 代码块。
        - 必须包含并展开：执行摘要、公司概况、基本面分析、技术分析、估值分析、新闻分析、综合评估、风险因素、投资建议、附录。
        - 基本面、技术面、估值、新闻四个章节都必须有实质内容，不能只写一句总结。
        - 尽量保留输入中的关键数字和判断；若数字之间冲突，按上述财务口径规则核验。无法统一时指出冲突并停止由该数字衍生的计算。
        - 投资建议必须包含评级/态度、关键观察区间、主要上行催化、主要下行风险和适合的投资者类型。
        
        现在直接输出最终报告正文。
        """

        # 根据模型选择决定使用哪种方式生成报告
        if model_choice == "local":
            # 使用本地FinR1模型
            logger.info(f"{WAIT_ICON} SummaryAgent: Using local FinR1 model...")
            local_model_path = os.getenv("FINR1_MODEL_PATH", "/root/code/Finance/FinR1")
            
            # 记录模型配置信息
            model_config = {
                "model": "FinR1",
                "temperature": SUMMARY_TEMPERATURE,
                "max_tokens": SUMMARY_MAX_TOKENS,
                "model_path": local_model_path
            }

            # 加载FinR1模型
            model, tokenizer = load_finr1_model(local_model_path)

            # 组合完整的提示词
            full_prompt = f"{system_prompt}\n\n{user_prompt}"

            # 记录LLM交互开始时间
            llm_start_time = time.time()

            # 使用FinR1模型生成最终报告
            final_report = generate_report_with_finr1(model, tokenizer, full_prompt)

            # 记录LLM交互执行时间
            llm_execution_time = time.time() - llm_start_time

        else:
            # 默认使用API接口
            logger.info(f"{WAIT_ICON} SummaryAgent: Using OpenAI API...")
            
            # 创建OpenAI模型（使用直接API调用，而不是ReAct框架进行汇总）
            api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
            base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
            model_name = os.getenv("OPENAI_COMPATIBLE_MODEL")

            # 验证必要的环境变量是否存在
            if not all([api_key, base_url, model_name]):
                logger.error(
                    f"{ERROR_ICON} SummaryAgent: Missing OpenAI environment variables.")
                current_data["summary_error"] = "Missing OpenAI environment variables."

                # 记录 Agent执行失败
                execution_logger.log_agent_complete(agent_name, current_data, time.time(
                ) - agent_start_time, False, "Missing OpenAI environment variables")

                return {"data": current_data, "messages": messages}

            # 记录模型配置信息
            model_config = {
                "model": model_name,
                "temperature": SUMMARY_TEMPERATURE,
                "max_tokens": SUMMARY_MAX_TOKENS,
                "api_base": base_url
            }

            # 准备汇总提示词消息列表
            summary_prompt_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            # 使用ChatOpenAI模型
            logger.info(f"{WAIT_ICON} SummaryAgent: Creating ChatOpenAI with model {model_name}")
            llm = create_chat_model(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=SUMMARY_TEMPERATURE,  # 降低随机性，减少不同运行之间的篇幅波动
                max_tokens=SUMMARY_MAX_TOKENS     # 提高上限，避免汇总时过度压缩四个分析章节
            )

            # 记录LLM交互开始时间
            llm_start_time = time.time()

            # 调用LLM生成最终报告
            llm_message = await llm.ainvoke(summary_prompt_messages)
            final_report = llm_message.content

            # 记录LLM交互执行时间
            llm_execution_time = time.time() - llm_start_time

        # 记录LLM交互详情，用于后续分析和优化
        execution_logger.log_llm_interaction(
            agent_name=agent_name,
            interaction_type="summary_generation",
            input_messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            output_content=final_report,
            model_config=model_config,
            execution_time=llm_execution_time
        )

        # 移除任何可能出现的markdown代码块标记
        final_report = final_report.replace(
            "```markdown", "").replace("```", "").strip()
        
        # 使用正则表达式截断"分析基准时间"那一行之后的内容
        final_report = truncate_report_at_baseline_time(final_report, current_time_info)

        missing_sections = find_missing_report_sections(final_report)
        if missing_sections:
            logger.warning(
                f"SummaryAgent: Final report missing required sections: {', '.join(missing_sections)}")

        logger.info(
            f"{SUCCESS_ICON} SummaryAgent: Final report generated for {company_name} ({stock_code}).")
        logger.debug(f"Final report preview: {final_report[:300]}...")

        # 将报告保存到Markdown文件
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # 处理公司名称和股票代码，确保文件名有意义
        if stock_code == "Unknown Stock" or stock_code == "Extracted from analysis":
            # 从用户查询中提取更有意义的名称
            query_based_name = user_query.replace(
                " ", "_").replace("分析", "").strip()
            if not query_based_name:
                query_based_name = "financial_analysis"
            safe_file_prefix = f"report_{query_based_name}"
        else:
            # 正常情况下使用公司名称和股票代码
            safe_company_name = company_name.replace(" ", "_").replace(".", "")
            if safe_company_name == "Unknown_Company" or safe_company_name == "Extracted_from_analysis":
                safe_company_name = user_query.replace(
                    " ", "_").replace("分析", "").strip()
                if not safe_company_name:
                    safe_company_name = "company"

            # 清理股票代码（移除可能的前缀）
            clean_stock_code = stock_code.replace("sh.", "").replace("sz.", "")
            safe_file_prefix = f"report_{safe_company_name}_{clean_stock_code}"

        report_filename = f"{safe_file_prefix}_{timestamp}.md"

        # 确保reports目录存在
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "reports")
        os.makedirs(reports_dir, exist_ok=True)

        report_path = os.path.join(reports_dir, report_filename)

        # 将报告写入文件
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(final_report)

        logger.info(
            f"{SUCCESS_ICON} SummaryAgent: Report saved to {report_path}")

        # 返回更新后的状态，包含最终报告
        current_data["final_report"] = final_report
        current_data["report_path"] = report_path

        # 记录 Agent执行成功
        total_execution_time = time.time() - agent_start_time
        execution_logger.log_agent_complete(agent_name, {
            "final_report_length": len(final_report),
            "report_path": report_path,
            "report_preview": final_report,
            "llm_execution_time": llm_execution_time,
            "total_execution_time": total_execution_time
        }, total_execution_time, True)

        return {"data": current_data, "messages": messages}

    except Exception as e:
        logger.error(
            f"{ERROR_ICON} SummaryAgent: Error generating final report: {e}", exc_info=True)
        current_data["summary_error"] = f"Error generating final report: {e}"

        # 即使出现错误也创建最小化的报告
        error_report = f"""
        # Analysis Report for {company_name} ({stock_code})
        
        **Error encountered during report generation**: {e}
        
        ## Available Analysis Fragments:
        
        - Fundamental Analysis: {"Available" if fundamental_analysis != "Not available" else "Not available"}
        - Technical Analysis: {"Available" if technical_analysis != "Not available" else "Not available"}
        - Value Analysis: {"Available" if value_analysis != "Not available" else "Not available"}
        - News Analysis: {"Available" if news_analysis != "Not available" else "Not available"}
        
        Please review the individual analyses directly for more information.
        """
        current_data["final_report"] = error_report

        # 也将错误报告保存到文件
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # 处理公司名称和股票代码，确保文件名有意义
        if stock_code == "Unknown Stock" or stock_code == "Extracted from analysis":
            # 从用户查询中提取更有意义的名称
            query_based_name = user_query.replace(
                " ", "_").replace("分析", "").strip()
            if not query_based_name:
                query_based_name = "financial_analysis"
            safe_file_prefix = f"error_report_{query_based_name}"
        else:
            # 正常情况下使用公司名称和股票代码
            safe_company_name = company_name.replace(" ", "_").replace(".", "")
            if safe_company_name == "Unknown_Company" or safe_company_name == "Extracted_from_analysis":
                safe_company_name = user_query.replace(
                    " ", "_").replace("分析", "").strip()
                if not safe_company_name:
                    safe_company_name = "company"

            # 清理股票代码（移除可能的前缀）
            clean_stock_code = stock_code.replace("sh.", "").replace("sz.", "")
            safe_file_prefix = f"error_report_{safe_company_name}_{clean_stock_code}"

        report_filename = f"{safe_file_prefix}_{timestamp}.md"

        # 确保reports目录存在
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "reports")
        os.makedirs(reports_dir, exist_ok=True)

        report_path = os.path.join(reports_dir, report_filename)

        # 将错误报告写入文件
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(error_report)

        logger.info(
            f"{ERROR_ICON} SummaryAgent: Error report saved to {report_path}")
        current_data["report_path"] = report_path

        # 记录 Agent执行失败
        execution_logger.log_agent_complete(
            agent_name, current_data, time.time() - agent_start_time, False, str(e))

        return {"data": current_data, "messages": messages}


# 本地测试函数
async def test_summary_agent():
    """汇总 Agent的测试函数"""
    from src.utils.state_definition import AgentState

    # 用于测试的示例状态，包含模拟分析结果
    test_state = AgentState(
        messages=[],
        data={
            "query": "分析嘉友国际",
            "stock_code": "603871",
            "company_name": "嘉友国际",
            "fundamental_analysis": "嘉友国际基本面分析：公司主营业务为跨境物流、供应链贸易以及供应链增值服务。财务状况良好，负债率较低，现金流充裕。近年来业绩稳步增长，毛利率保持在行业较高水平。",
            "technical_analysis": "嘉友国际技术分析：短期内股价处于上升通道，突破了200日均线。RSI指标显示股票尚未达到超买区域。MACD指标呈现多头形态，成交量有所放大，支持价格继续上行。",
            "value_analysis": "嘉友国际估值分析：当前市盈率为15倍，低于行业平均水平。市净率为1.8倍，处于合理区间。与同行业公司相比，嘉友国际的估值较为合理，具有一定的投资价值。",
            "news_analysis": "嘉友国际新闻分析：近期公司发布了2023年业绩预告，预计净利润同比增长15-25%，超出市场预期。同时，公司宣布与多家国际物流巨头达成战略合作，市场反应积极。分析师普遍上调了目标价，市场情绪偏向乐观。"
        },
        metadata={}
    )

    # 运行 Agent并输出结果
    result = await summary_agent(test_state)
    print("Summary Report:")
    print(result.get("data", {}).get("final_report", "No report generated"))
    print(
        f"Report saved to: {result.get('data', {}).get('report_path', 'Not saved')}")

    return result

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_summary_agent())
