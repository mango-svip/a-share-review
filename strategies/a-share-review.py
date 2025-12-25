from collections.abc import Generator
from copy import deepcopy
from typing import Any

from dify_plugin.entities.agent import AgentInvokeMessage
from dify_plugin.entities.invoke_message import InvokeMessage
from dify_plugin.entities.model.llm import LLMModelConfig, LLMResult
from dify_plugin.entities.model.message import PromptMessage, UserPromptMessage, PromptMessageContentType, \
    SystemPromptMessage
from dify_plugin.interfaces.agent import AgentStrategy, AgentModelConfig, ToolEntity
from pydantic import BaseModel

from . import replay_a_share

class FunctionCallingParams(BaseModel):
    query: str = ""
    instruction: str | None
    model: AgentModelConfig
    tools: list[ToolEntity] | None
    maximum_iterations: int = 3




class AShareReviewAgentStrategy(AgentStrategy):

    query: str = ""
    instruction: str | None = ""

    @property
    def _user_prompt_message(self) -> UserPromptMessage:
        return UserPromptMessage(content=self.query)

    @property
    def _system_prompt_message(self) -> SystemPromptMessage:
        return SystemPromptMessage(content=self.instruction)




    def _organize_prompt_messages(
        self,
        current_thoughts: list[PromptMessage],
        history_prompt_messages: list[PromptMessage],
    ) -> list[PromptMessage]:
        prompt_messages = [
            *history_prompt_messages,
            *current_thoughts,
        ]
        if len(current_thoughts) != 0:
            prompt_messages = self._clear_user_prompt_image_messages(prompt_messages)
        return prompt_messages

    def _clear_user_prompt_image_messages(self, prompt_messages: list[PromptMessage]) -> list[PromptMessage]:
        prompt_messages = deepcopy(prompt_messages)
        for prompt_message in prompt_messages:
            if isinstance(prompt_message, UserPromptMessage) and isinstance(prompt_message.content, list):
                prompt_message.content = "\n".join(
                    [
                        content.data
                        if content.type == PromptMessageContentType.TEXT
                        else "[image]"
                        if content.type == PromptMessageContentType.IMAGE
                        else "[file]"
                        for content in prompt_message.content
                    ]
                )
        return prompt_messages

    def create_text_message(self, text: str) -> AgentInvokeMessage:
        return self.response_type(
            type=InvokeMessage.MessageType.TEXT,
            message=InvokeMessage.TextMessage(text=text),
        )


    def _invoke(self, parameters: dict[str, Any]) -> Generator[AgentInvokeMessage, None, None]:
        fc_params = FunctionCallingParams(**parameters)
        model = fc_params.model

        stop = model.completion_params.get("stop", []) if model.completion_params else []
        model_config = LLMModelConfig(**model.model_dump(mode="json"))

        # Prepare messages
        history_prompt_messages = model.history_prompt_messages
        history_prompt_messages.insert(0, self._system_prompt_message)
        
        # --- Step 1: Start & Fetch Spot Data ---
        yield self.create_text_message(text= "🚀 **开始执行 A 股复盘任务**\n\n正在获取全市场实时行情数据，请稍候...\n")
        
        spot_df = replay_a_share.fetch_a_share_spot()
        if spot_df.empty:
            yield self.create_text_message(text="❌ **错误**：获取行情数据为空，可能是非交易时间或网络问题。\n")
            return

        yield self.create_text_message(text=f"✅ 行情获取完成，共获取 **{len(spot_df)}** 只标的。\n正在进行基础风控筛选与数据清洗...\n")

        # --- Step 2: Filter & Risk Check ---
        filtered_df = replay_a_share.basic_filter(spot_df)
        candidate_df = replay_a_share.pre_select_candidates(filtered_df)
        
        # This step might take time due to historical data fetching for risk check
        yield self.create_text_message(text=f"✅ 初筛完成，剩余 **{len(candidate_df)}** 只活跃标的。\n正在拉取历史K线进行流动性与面值退市风险评估...\n")
        
        safe_df, all_risk_df = replay_a_share.apply_basic_risk_filter(candidate_df)
        
        yield self.create_text_message(text=f"✅ 风控评估完成，最终保留 **{len(safe_df)}** 只高潜标的。\n正在获取市场整体环境数据（指数、板块）...\n")

        # --- Step 3: Context & Prompt ---
        index_list = replay_a_share.fetch_index_snapshot()
        industry_list = replay_a_share.fetch_industry_board_top(top_n=10)
        
        market_text = replay_a_share.build_market_text(all_risk_df, max_rows=replay_a_share.MAX_STOCKS_FOR_LLM)
        index_text = replay_a_share.build_index_text(index_list)
        industry_text = replay_a_share.build_industry_text(industry_list)
        
        prompt_str = replay_a_share.build_llm_prompt(market_text, index_text, industry_text)
        
        data_context = {
            "index_list": index_list,
            "industry_list": industry_list,
            "all_risk_df": all_risk_df,
            "safe_df": safe_df
        }

        yield self.create_text_message(text="✅ 数据准备完毕，正在调用大模型进行深度复盘与资金风格分析...\n\n")

        # --- Step 4: LLM Call ---
        prompt_messages = self._organize_prompt_messages(
            history_prompt_messages=history_prompt_messages,
            current_thoughts=[], 
        )
        prompt_messages.append(UserPromptMessage(content=prompt_str))

        response: LLMResult = self.session.model.llm.invoke(
            model_config=model_config,
            prompt_messages=prompt_messages,
            stop=stop,
            stream=False,
        )

        llm_output = response.message.content
        
        # --- Step 5: Final Report ---
        try:
            json_result = replay_a_share.extract_json_from_text(llm_output)
            final_report = replay_a_share.generate_markdown_report(data_context, json_result)
        except Exception as e:
            final_report = f"❌ **生成报告失败**\nAI 原始输出: {llm_output}\n错误详情: {e}"

        yield self.create_text_message(text=final_report)
