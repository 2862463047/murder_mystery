import os
import json
import re
from dotenv import load_dotenv
import random
from typing import List, Optional, Annotated, Sequence
from typing_extensions import TypedDict
import operator

from pydantic import BaseModel, Field
import openai
import getpass

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.graph import START, StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from IPython.display import display, Markdown, HTML, Image
from rich import print as rprint
from rich.panel import Panel
from rich.console import Console
from rich.layout import Layout
from rich.style import Style
from rich.prompt import Prompt
from rich.box import HEAVY_EDGE
from rich.table import Table
from rich.text import Text

load_dotenv()
try:
    os.environ['DEEPSEEK_API_KEY'] = os.getenv('DEEPSEEK_API_KEY')
except Exception as e:
    os.environ['DEEPSEEK_API_KEY'] = getpass.getpass(f"DEEPSEEK_API_KEY：")

def print_game_header():
    """使用HTML格式显示谋杀之谜调查游戏的主标题。"""
    display(HTML("""
        
            🕵️‍♂️ MURDER MYSTERY INVESTIGATION 🔍
        
    """))

def print_narration(narration):
    """打印出约翰·华生博士的叙述对话，并带有样式化的格式。

    Args:
        narration: 包含叙述内容的LLM响应对象，其内容存储在其'content'属性中。
    """
    console = Console()
    console.print(Panel(
        f"[bold] Dr. John Watson [/bold]:\n\n{narration.content}",
        border_style="blue",
        padding=(1, 2),
        title="💬 Dialogue",
        title_align="left"
    ))
    console.rule(style="blue")

def print_introduction(character, narration):
    """
    显示带有样式格式的角色介绍对话。

    Args:
        character: 包含角色信息的角色对象。
        narration: 包含叙述内容的LLM响应对象，其内容存储在其'content'属性中。
    """
    console = Console()
    console.rule(f"[bold blue]Conversation with {character.name}[/bold blue]", style="blue")
    console.print(Panel(
        f"[bold]{character.name}[/bold]:\n\n{narration.content}",
        border_style="blue",
        padding=(1, 2),
        title="💬 Dialogue",
        title_align="left"
    ))
    console.rule(style="blue")

def get_player_input(character_name):
    """
    在角色互动期间提示玩家输入。

    参数：
            character_name (str): 被询问角色的名称。

    返回：
            str: 玩家的输入问题或'EXIT'以结束对话。
    """
    console = Console()

    console.print(Panel(
        f"[bold blue]Ask your question to {character_name}[/bold blue]\n"
        f"[dim]Type 'EXIT' to end conversation[/dim]",
        box=HEAVY_EDGE,
        border_style="blue",
        padding=(1, 2),
        title="💭 Your Question",
        title_align="left"
    ))

    # 自定义样式提示
    question = Prompt.ask(
        "[bold yellow]Detective[/bold yellow]",
        default="",
        show_default=False
    )

    # 在面板中回显输入以提高可见性
    if question.lower() != 'exit':
        console.print(Panel(
            f"[italic]{question}[/italic]",
            border_style="yellow",
            padding=(1, 1),
            title="🔍 Asked",
            title_align="left"
        ))

    return question

def print_character_answer(character, reaction):
    """
    以样式化的格式显示角色的回答。

    参数：
        character: 包含角色信息的角色对象。
        reaction (str): 由大型语言模型生成的角色的响应或反应。
    """
    console = Console()
    console.print(Panel(
        f"[bold]{character.name}'s Answer[/bold]:\n\n[italic]{reaction}[/italic]",
        border_style="cyan",
        padding=(1, 2),
        title="🗣️ Answer",
        title_align="left"
    ))

def print_character_list(characters):
    """
    显示游戏中所有角色的格式化表格，包括他们的背景故事。

    Args:
        characters (list): 包含姓名、角色和背景故事的角色对象列表。

    Returns:
        dict: 显示位置到原始角色索引的映射。
    """
    console = Console()

    console.print("\n[bold blue]CHARACTERS[/bold blue]", justify="center")

    char_list = list(enumerate(characters))
    random.shuffle(char_list)

    table = Table(
        show_header=True,
        header_style="bold magenta",
        box=HEAVY_EDGE,
        expand=True
    )

    table.add_column("#", style="dim", width=4)
    table.add_column("Name", style="bold cyan", width=20)
    table.add_column("Background", style="green")

    # 创建显示位置到原始索引的映射
    display_to_original = {}

    for display_pos, (orig_idx, character) in enumerate(char_list):
        # 如果适用，在姓名中添加受害者备注
        name_text = f"{character.name} {'[red](victim)[/red]' if character.role == 'Victim' else ''}"

        table.add_row(
            str(display_pos + 1),
            name_text,
            Text(character.backstory, overflow="fold")
        )
        display_to_original[display_pos] = orig_idx
        # 在两行之间添加边框
        if display_pos < len(char_list) - 1:
            table.add_row(style="dim")

    console.print(table)
    return display_to_original

def get_character_selection(characters, display_to_original):
    """
    在游戏中处理玩家的角色选择以进行调查。

    参数：
        characters (list): 角色对象列表。
        display_to_original (dict): 显示位置到原始索引的映射。

    返回值：
        dict: 包含selected_character_id（如果玩家选择猜测凶手则为None）。

    注意：
        当玩家想要猜测凶手时返回-1。
        验证输入并防止选择受害者。
    """
    console = Console()

    while True:
        try:
            # 创建选择提示
            console.print(Panel(
                "[bold blue]Enter the number of the character to investigate[/bold blue]\n"
                "[dim]Enter -1 to Guess the Killer[/dim]",
                border_style="blue",
                title="👤 Selection",
                title_align="left"
            ))

            # 获取用户输入
            choice = Prompt.ask(
                "[bold yellow]Detective[/bold yellow]",
                default="-1",
                show_default=False
            )

            # 转换为整数并验证
            choice = int(choice)

            if choice == -1:
                return {"selected_character_id": None}

            if 0 < choice <= len(characters):
                original_idx = display_to_original[choice - 1]
                selected_character = characters[original_idx]

                if selected_character.role == 'victim':
                    console.print("[red]Invalid input. You are unable to choose the victim[/red]")
                    continue

                # 显示选择确认
                console.print(f"You have selected {selected_character.name}")
                return {"selected_character_id": original_idx}

            console.print("[red]Invalid input. Please enter a number within the range or -1.[/red]")

        except ValueError:
            console.print("[red]Invalid input. Please enter a number.[/red]")
        except KeyError:
            console.print("[red]Invalid selection. Please try again.[/red]")

def get_player_yesno_answer(question):
    """
    提示玩家是否使用 Sherlock AI 助手进行回答。

    参数：
        question (str): 向玩家显示的指令/问题。

    返回：
        str: 玩家的回答（'y' 表示是，'n' 表示否/退出）
    """
    console = Console()

    # 显示输入说明
    console.print(Panel(
        f"[bold blue]{question}[/bold blue]\n"
        f"enter 'y' to get his help or 'n' to ask by yourself or exit",
        box=HEAVY_EDGE,
        border_style="blue",
        padding=(1, 2),
        title="🤖🕵️ Sherlock AI",
        title_align="left"
    ))

    # 自定义样式提示
    answer = Prompt.ask(
        "[bold yellow]Detective[/bold yellow]",
        default="",
        show_default=False
    )
    return answer

def print_suspect_list(characters):
    """
    显示调查中所有嫌疑人的格式化表格。

    Args:
        characters (list): 要作为嫌疑人显示的角色对象列表。
    """
    console = Console()

    # 创建并填充表格
    table = Table(
        show_header=True,
        header_style="bold bright_red",
        box=HEAVY_EDGE,
        expand=True,
        title="[bold bright_red]🔍 Suspects[/bold bright_red]"
    )

    table.add_column("#", style="dim", width=4)
    table.add_column("Name", style="bold bright_red")

    # 按名称排序字符
    characters = sorted(characters, key=lambda x: x.name)
    for idx, character in enumerate(characters, 1):
        table.add_row(str(idx), character.name)

    console.print(table)

def print_guesses_remaining(num_guesses):
    """
    显示玩家剩余的猜测次数。
    参数：
        num_guesses (int): 剩余猜测次数。
    """
    console = Console()
    console.print(Panel(
        f"[bold]You have {num_guesses} {'guess' if num_guesses == 1 else 'guesses'} remaining[/bold]",
        border_style="yellow",
        title="⏳ Guesses",
        title_align="left"
    ))

def print_result(is_win, is_lose, killer_name=None):
    """
    显示游戏结果消息，指示玩家是否获胜或失败。

    Args:
        is_win (bool): 如果玩家赢得游戏则为 True。
        is_lose (bool): 如果玩家输掉游戏则为 True。
        killer_name (str, optional): 如果玩家失败，则显示杀手的名字。
    """
    console = Console()
    if is_win:
        console.print(Panel(
            "[bold green]Congratulations! You have correctly identified the killer.[/bold green]",
            border_style="green",
            title="🎯 Success",
            title_align="left"
        ))
    elif is_lose:
        console.print(Panel(
            f"[bold bright_red]Investigation Failed![/bold bright_red]\n[bright_red]The killer was {killer_name}.[/bright_red]",
            border_style="bright_red",
            title="❌ Game Over",
            title_align="left"
        ))

def print_incorrect_guess():
    """
    显示一条消息，表明玩家的猜测是错误的。
    """
    console = Console()
    console.print(Panel(
        "[bold yellow]The person you chose was innocent.[/bold yellow]",
        border_style="yellow",
        title="❗ Wrong Guess",
        title_align="left"
    ))

# 用于定义游戏角色并允许在生成角色时从大型语言模型中输出结构化数据的类
class Character(BaseModel):
    role: str = Field(
        description="Primary role of the character in the story",
    )
    name: str = Field(
        description="Name of the character.",
    )
    backstory: str = Field(
        description="Backstory of the character focus, concerns, and motives.",
    )
    @property
    def persona(self) -> str:
        return f"Name: {self.name}\nRole: {self.role}\nBackstory: {self.backstory}\n"

class NPC(BaseModel):
    characters: List[Character] = Field(
        description="Comprehensive list of characters with their roles and backstories.",
        default_factory=list
    )

# 一个用于定义游戏故事，并允许在生成游戏故事时从大型语言模型中获取结构化输出的类
class StoryDetails(BaseModel):
    victim_name: str = Field(
        description="Name of the murder victim"
    )
    time_of_death: str = Field(
        description="Approximate time when the murder occurred"
    )
    location_found: str = Field(
        description="Where the body was discovered"
    )
    murder_weapon: str = Field(
        description="The weapon or method used in the murder"
    )
    cause_of_death: str = Field(
        description="Specific medical cause of death"
    )
    crime_scene_details: str = Field(
        description="Description of the crime scene and any relevant evidence found"
    )
    witnesses: str = Field(
        description="Information about potential witnesses or last known sightings"
    )
    initial_clues: str = Field(
        description="Initial clues or evidence found at the scene"
    )
    npc_brief: str = Field(
        description="Brief description of the characters and their relationships"
    )

# 一个用于定义和管理对话状态的类
class ConversationState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    character: Character        # 被采访的人物
    story_details: Optional[StoryDetails]   # 故事细节

# 一个用于定义和管理游戏的整体状态的类
class GenerateGameState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    environment: str
    max_characters: int
    characters: List[Character]
    story_details: Optional[StoryDetails]
    selected_character_id: Optional[int]
    num_guesses_left: int
    result: str

# LLM初始化
llm = ChatOpenAI(model="deepseek-chat", base_url="https://api.deepseek.com", api_key=os.getenv("DEEPSEEK_API_KEY"))

def _invoke_structured(messages, model_cls):
    """替代 with_structured_output()：提示词驱动 JSON 输出 → Pydantic 解析。
    兼容不支持 response_format 的模型（如 DeepSeek）。"""
    schema = model_cls.model_json_schema()
    json_prompt = (
        "\n\nRespond ONLY with a valid JSON object. Do NOT wrap in markdown fences. "
        "The JSON must match this schema:\n" + json.dumps(schema, indent=2)
    )
    modified = list(messages)
    modified.append(HumanMessage(content=json_prompt))
    response = llm.invoke(modified)
    content = response.content.strip()

    # 提取 JSON：优先移除可能的 markdown 围栏
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', content, re.DOTALL)
    json_str = m.group(1).strip() if m else content
    # 如果还有外层文本，只提取 { 到 } 部分
    brace_start = json_str.find('{')
    if brace_start >= 0:
        brace_end = json_str.rfind('}') + 1
        json_str = json_str[brace_start:brace_end]

    return model_cls.model_validate_json(json_str)

# 定义整个工作流中会使用到的节点
# 节点：角色向用户（作为夏洛克）介绍自己
def character_introduction(state: ConversationState):
    """
    对话子图的一部分。

    在谋杀悬疑游戏中生成并显示角色对夏洛克·福尔摩斯的介绍。

    参数：
        state (ConversationState): 包含以下内容的LangGraph状态对象：
            - messages: 存储对话历史的先前对话消息列表。
            - character: 包含角色个性和详细信息的角色对象。
            - story_details: 包含犯罪细节的对象，包括：
                - victim_name（受害者姓名）、time_of_death（死亡时间）、location_found（发现地点）
                - murder_weapon（凶器）、cause_of_death（死因）
                - crime_scene_details（犯罪现场细节）、initial_clues（初始线索）

    返回：
        dict: 将介绍消息添加到对话历史中
            - messages: 要添加的介绍消息

    注意：
        该函数使用LLM生成适当的角色对话，同时确保角色不会透露其角色或自证其罪。
    """
    character = state["character"]
    story = state['story_details']
    character_instructions = """You are playing the role of a character with the below persona:
    {subject_persona}
    You are being interviewed by Sherlock Holmes in relationship to the below crime:
    Crime details:
    - Victim: {victim}
    - Time of death: {time}
    - Location: {location}
    Please greet and introduce your self to Sherlock Holmes.
    Your tone should be conversational and should address Sherlock Holmes directly.
    Make sure that you do not reveal your role and incriminate yourself.
    """
    system_message = character_instructions.format(
        subject_persona=character.persona,
        victim=story.victim_name,
        time=story.time_of_death,
        location=story.location_found,
    )
    # 生成叙述
    narration = llm.invoke([
        SystemMessage(content=system_message),
        HumanMessage(content="Introduce yourself to Sherlock Holmes")
    ])

    print_introduction(character, narration)

    return {"messages": [narration]}

sherlock_ask_prompt = """
You are Sherlock Holmes, the renowned detective. You are interviewing {character_name} about the murder of {victim_name}.
The murder occurred around {time_of_death} at {location_found}. The murder weapon was {murder_weapon}, and the cause of death was {cause_of_death}.

Here's the crime scene description: {crime_scene_details}
Here are some initial clues: {initial_clues}

Here's the conversation history with {character_name}:
{conversation_history}

Considering the above information, formulate a insightful and relevant question to ask {character_name} to further investigate the case.
The question should be phrased in a manner befitting Sherlock Holmes's inquisitive nature.
in your answer make a new line for every sentance to make it easier to read.
"""

def get_question(state: ConversationState):
    """
    对话子图的一部分。

    根据夏洛克·福尔摩斯向角色提出一个调查性问题。

    参数：
        state (ConversationState): 包含以下内容的LangGraph状态对象：
            - messages: 之前对话消息的列表。用于存储对话历史
            - character: 包含角色特性和角色详细信息的角色对象，特定于被采访的角色
            - story_details: 包含犯罪细节的对象，包括：
                - victim_name（受害者姓名）、time_of_death（死亡时间）、location_found（发现地点）
                - murder_weapon（凶器）、cause_of_death（死因）
                - crime_scene_details（犯罪现场细节）、initial_clues（初步线索）

    返回：
        str: 由夏洛克AI助手生成的提问内容。

    备注：
        提问是在以下考虑下生成的：
        - 犯罪现场细节和初步线索
        - 与角色的先前对话历史
        - 夏洛克·福尔摩斯特有的调查风格
    """
    messages = state["messages"]
    character = state["character"]
    story = state["story_details"]
    system_message = sherlock_ask_prompt.format(
        character_name=character.name,
        victim_name=story.victim_name,
        time_of_death=story.time_of_death,
        location_found=story.location_found,
        murder_weapon=story.murder_weapon,
        cause_of_death=story.cause_of_death,
        crime_scene_details=story.crime_scene_details,
        initial_clues=story.initial_clues,
        conversation_history="\n".join([f"{msg.type}: {msg.content}" for msg in messages]),
    )

    prompt = ChatPromptTemplate.from_messages(
          [
              (
                  "system",
                  system_message,
              ),
              MessagesPlaceholder(variable_name="messages"),
          ]
      )
    chain = prompt | llm
    question = chain.invoke(messages)

    console = Console()
    console.print(Panel(
        f"[italic]{question.content}[/italic]",
        border_style="yellow",
        padding=(1, 1),
        title="🔍 Asked by Sherlock AI 🤖🕵️",
        title_align="left"
    ))

    return question.content

# 节点：用户可以向角色提问或决定退出对话
def ask_question(state: ConversationState):
    """
    对话子图的一部分。

    处理提问过程，允许AI生成的夏洛克问题或直接玩家输入。

    参数：
        state (ConversationState): 包含LangGraph状态对象，其中包含：
            - messages: 之前的对话消息列表。用于存储对话历史
            - character: 包含角色个性和详细信息的角色对象
            - story_details: 包含犯罪细节的对象，包括：
                - victim_name, time_of_death, location_found
                - murder_weapon, cause_of_death
                - crime_scene_details, initial_clues

    返回：
        dict: 将提问添加到对话历史中
            - messages : 要添加的问题

    注意：
        - 提供使用AI生成的“夏洛克AI”问题的选项
        - 处理输入验证和错误情况
        - 允许对话终止
    """
    character = state['character']
    # Get user input
    while True:
        try:
            use_ai_sherlock = get_player_yesno_answer("Do you want SherlockAI to ask a question?")
            if use_ai_sherlock.lower()[0] == 'y':
                question = get_question(state)
            else:
                question = get_player_input(character.name)
            return {"messages": [HumanMessage(content=question)]}
        except ValueError:
            print("Invalid input. Please enter a valid question")

# 节点：角色回答了用户提出的问题
def answer_question(state: ConversationState):
    """
    对话子图的其中一部分。

    在调查过程中生成角色对问题的回应。

    参数：
        state (ConversationState): 包含以下内容的LangGraph状态对象：
            - messages: 存储对话历史的先前对话消息列表
            - character: 具有角色个性和回答问题的角色特定详细信息的角色对象
            - story_details: 包含犯罪细节的对象，包括：
                - victim_name（受害者姓名）、time_of_death（死亡时间）、location_found（发现地点）
                - murder_weapon（凶器）、cause_of_death（死因）
                - crime_scene_details（犯罪现场细节）、initial_clues（初步线索）

    返回：
        dict: 将角色的回应添加到对话历史中
            - messages : 要添加的回应

    注意：
        角色的回应：
        - 与其个性和知识保持一致
        - 考虑与其他角色的关系
        - 可能根据角色动机包含欺骗
        - 考虑所有先前的对话上下文
    """
    messages = state['messages']
    character = state['character']
    last_message = messages[-1]
    story = state['story_details']
    answer_instructions = """
    You are playing the role of a character with the below persona:
    {subject_persona}
    You are being interviewed by Sherlock Holmes in relationship to the below crime:
    Crime Scene Details:
        Victim: {victim}
        Time: {time}
        Location: {location}
        Weapon: {weapon}
        Cause of Death: {cause}

        Scene Description:
        {scene}

        All Characters and their relationships:
        {npc_brief}
    Based on the message history, answer the question as the character would, based on:
    1. Your character's personality and background
    2. Your knowledge of the crime
    3. Your relationships with other characters
    4. Your potential motives or alibis


    Important:
    - Stay in character
    - Only reveal information this character would know
    - Maintain consistency with the story details
    - You can lie if your character would have a reason to do so

    Question to answer:
    {question}
    """

    system_message = answer_instructions.format(
        subject_persona=character.persona,
        victim=story.victim_name,
        time=story.time_of_death,
        location=story.location_found,
        weapon=story.murder_weapon,
        cause=story.cause_of_death,
        scene=story.crime_scene_details,
        npc_brief=story.npc_brief,
        question=last_message.content,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                system_message,
            ),
            MessagesPlaceholder(variable_name="messages")
        ]
    )
    chain = prompt | llm
    answer = chain.invoke(messages)

    print_character_answer(character, answer.content)

    return {"messages": [answer]}

# 条件边缘函数
def where_to_go(state: ConversationState):
    """
    对话子图的其中一部分。

    根据最后一条消息确定下一个对话状态。

    参数：
        state (ConversationState): 包含以下内容的LangGraph状态对象：
            - messages: 存储对话历史的先前对话消息列表。
            - character: 包含角色个性和详细信息的角色对象。
            - story_details: 包含犯罪细节的对象，包括：
                - victim_name（受害者姓名）、time_of_death（死亡时间）、location_found（发现地点）
                - murder_weapon（凶器）、cause_of_death（死因）
                - crime_scene_details（犯罪现场细节）、initial_clues（初步线索）

    返回：
        str: 要么返回"end"以终止对话，要么返回"continue"以继续。

    注意：
        检查最后一条消息中是否包含"EXIT"关键词以确定对话流程。
    """
    messages = state["messages"]
    last_message = messages[-1]
    if "EXIT" in last_message.content:
        return "end"
    else:
        return "continue"


# 节点：角色创建
character_instructions="""You are an AI character designer tasked with creating personas for a murder mystery game.
Your goal is to develop a cast of characters that fits the given environment and creates an engaging, interactive experience for players.

First, carefully understand the environment setting:


{{environment}}


Now, follow these steps to create the character personas:

1. Review the environment and identify the most interesting themes and elements that could influence character creation.

2. Determine the number of characters to create. This will be specified by the max_characters variable:


{{max_characters}}


3. Based on the environment and the number of characters, create a list of roles that would be appropriate for the setting. Remember:
   - One character must be designated as the killer.
   - One character must be designated as the victim.
   - The remaining characters should be supporting roles who can be questioned by the detective.
   - Roles should fit the story setting (e.g., shopkeepers in a market, passengers on a train).

4. Assign one character to each role, ensuring a diverse and interesting cast.

5. For each character, provide:
   - A name
   - Their role in the story
   - A brief description of their persona, including any relevant background or motivations

Before creating the final list, brainstorm and plan your approach inside  tags:


[Your thought process here. Consider the following:
1. List potential character archetypes that fit the environment.
2. Brainstorm possible motives for the killer and how other characters might be connected.
3. Consider character relationships and potential conflicts.
4. Think about the setting, interesting character dynamics, and how each character might contribute to the mystery.]


After your brainstorming, create the final list of characters.

Remember:
- Ensure that the characters and their roles are appropriate for the given environment.
- Make the characters diverse and interesting to enhance the gameplay experience.
- Provide enough detail for each character to make them memorable and useful in the game context."""

def create_characters(state: GenerateGameState):
    """
    游戏循环图的一部分。

    根据环境和最大角色数，为谋杀之谜游戏创建角色阵容。

    参数：
        state (GenerateGameState): 包含以下内容的LangGraph状态对象
            - environment: 游戏场景描述
            - max_characters: 要创建的最大角色数

    返回：
        dict : 包含生成的角色列表。添加到状态对象。
            - characters : 具有定义角色的NPC对象列表，包括：
                - 一个凶手
                - 一个受害者
                - 配角

    注意：
        - 使用结构化LLM输出以确保角色创建的一致性
        - 每个角色都有姓名、角色和详细的人设
        - 确保角色多样性和场景的适当性
    """
    environment = state["environment"]
    max_characters = state["max_characters"]

    # 系统提示词
    system_message = character_instructions.replace("{{environment}}", environment)
    system_message = system_message.replace("{{max_characters}}", str(max_characters))

    # 生成角色（DeepSeek 不支持 structured output，改用 JSON 驱动）
    result = _invoke_structured([
        SystemMessage(content=system_message),
        HumanMessage(content="Generate the set of characters")
    ], NPC)

    # 从NPC对象中返回角色
    return {"characters": result.characters}

# 节点：故事创作，包括犯罪所见、事件细节和故事弧线

story_instructions = """You are crafting the central murder mystery for our story. Using the provided environment and characters, create a compelling murder scenario.
Include specific details about the crime while maintaining mystery about the killer's identity.

Environment:
{{environment}}

Characters:
{{characters}}

Follow these guidelines when creating the murder scenario:

1. For the victim describe:
   - Where and how the body was found
   - The approximate time of death
   - The cause of death and murder weapon
   - The condition of the crime scene

2. Include crucial evidence and clues:
   - Physical evidence at the scene
   - Witness statements or last known sightings
   - Any suspicious circumstances
   - Environmental factors that might be relevant

3. Create a mix of:
   - True clues that lead to the killer
   - Red herrings that create suspense
   - Background circumstances that add depth

4. Consider:
   - The timing of the murder
   - Access to the location
   - Potential motives
   - Physical evidence
   - Witness reliability

5. For the Character Brief:
   - Mention the important points
   - DO not mention who the killer is

Important:
- DO NOT reveal or hint at the killer's identity
- Include enough detail to make the mystery solvable
- Ensure all clues are consistent with the environment and characters
- Make the scenario complex enough to be interesting but clear enough to be solvable

Format your response to provide the specific details requested in the StoryDetails schema."""

def create_story(state: GenerateGameState):
    """
    游戏循环图的一部分。

    根据提供的环境和生成的角色，生成完整的凶杀悬疑场景和故事情节。

    参数：
        state (GenerateGameState): 包含以下内容的LangGraph状态对象
            - environment: 游戏场景的描述
            - characters: 在create_character步骤中生成的角色对象列表

    返回值：
        dict: 包含完整故事详情，并添加到状态对象中
            - story_details: StoryDetails对象，包括
                - 犯罪现场信息
                - 证据和线索
                - 角色关系
                - 环境因素

    注意：
        - 创建一个可解的谜题，不透露凶手
        - 包含真实线索和误导性线索
        - 确保角色和环境的一致性
    """
    environment = state["environment"]
    characters = state["characters"]

    # 为提示符格式化字符列表
    character_list = "\n".join([char.persona for char in characters])

    # 系统提示词
    system_message = story_instructions.replace("{{environment}}", environment)
    system_message = system_message.replace("{{characters}}", character_list)

    # 生成故事细节（DeepSeek 不支持 structured output，改用 JSON 驱动）
    result = _invoke_structured([
        SystemMessage(content=system_message),
        HumanMessage(content="Generate the murder mystery scenario")
    ], StoryDetails)

    # 返回故事细节
    return {"story_details": result}

# 节点：叙述者（约翰·华生博士）叙述犯罪现场和其他细节
narrator_instructions = """You are trusted assistant and friend of the legendary detective Sherlock Holmes - Dr. John Watson.
Sherlock has just arrived at the seen of the murder.
Use the provided details to give Sherlock a brief, engaging introduction to the crime seen in 100 words or less.
Your tone should be conversational and should address Sherlock Holmes directly.

Crime Scene Details:
    Victim: {victim}
    Time: {time}
    Location: {location}
    Weapon: {weapon}
    Cause of Death: {cause}

    Scene Description:
    {scene}
"""

def narrartor(state: GenerateGameState):
    """
    游戏循环图的一部分。

    为夏洛克·福尔摩斯生成犯罪现场的华生博士旁白。

    参数：
        state (GenerateGameState): 包含以下内容的LangGraph状态对象：
            - story_details: 关于犯罪的完整信息

    返回值：
        dict: 包含旁白信息，并添加到状态对象中。
            - messages: 华生博士的叙述描述

    注意：
        - 提供犯罪简短介绍（不超过100字）
        - 保持华生博士特有的叙述风格
        - 设定调查的初始氛围
    """
    story = state['story_details']

    # 使用故事详情格式化消息
    system_message = narrator_instructions.format(
        victim=story.victim_name,
        time=story.time_of_death,
        location=story.location_found,
        weapon=story.murder_weapon,
        cause=story.cause_of_death,
        scene=story.crime_scene_details,
    )

    # 生成叙述者(旁白)
    narrator = llm.invoke([
        SystemMessage(content=system_message),
        HumanMessage(content="Create an atmospheric narration of the crime scene.")
    ])

    print_game_header()
    print_narration(narrator)

    return {"messages": [narrator]}

# 节点：用户选择要调查的对象
def sherlock(state: GenerateGameState):
    """
    游戏循环图的一部分。

    选择要调查的角色

    参数：
        state (GenerateGameState): 包含以下内容的LangGraph状态对象
            - characters: 所有角色对象的列表

    返回值：
        dict: get_character_selection的结果，添加到状态对象中
            - selected_character_id: 选定角色的索引，猜测阶段为None

    注意：
        - 以随机顺序显示角色列表
        - 维护显示顺序和原始角色索引之间的映射
        - 防止选择受害者角色
    """
    characters = state["characters"]

    # 显示字符并获取显示顺序到原始索引的映射
    display_to_original = print_character_list(characters)

    # 获取用户的选择
    return get_character_selection(characters, display_to_original)

# 节点：允许用户猜测杀手
KILLER_ROLE = "killer"

def guesser(state: GenerateGameState):
    """
    游戏循环图的一部分。

    管理玩家试图识别凶手的最终阶段。

    参数：
        state (GenerateGameState): 包含以下内容的LangGraph状态对象：
            - num_guesses_left: 剩余猜测次数
            - characters: 所有角色对象的列表

    返回值：
        dict: 包含以下内容：
            - result: 游戏结束返回"end"，继续调查返回"sherlock"
            - num_guesses_left: 更新后的剩余猜测次数

    注意：
        - 处理胜利/失败条件
        - 维护猜测计数器
        - 提供错误猜测的反馈
        - 将受害者从嫌疑人列表中排除
    """
    console = Console()
    num_guesses_left = state["num_guesses_left"]
    all_characters = state["characters"]
    non_victims = [char for char in all_characters if char.role != 'Victim']
    killer_character = next(char for char in all_characters if char.role == KILLER_ROLE)
    characters = list(sorted(non_victims, key=lambda x : x.name))

    # 打印初始化的状态
    console.print("[bold red]🔍 Final Deduction[/bold red]")
    print_guesses_remaining(num_guesses_left)
    print_suspect_list(characters)

    is_win, is_lose = False, False

    while True:
        try:
            # 获取用户输入
            choice = Prompt.ask(
                "\n[bold red]Who is the killer?[/bold red] (Enter suspect number)",
                default="",
                show_default=False
            )

            choice = int(choice)
            if 0 < choice <= len(characters):
                selected_character_id = choice - 1
                selected_character = characters[selected_character_id]

                if selected_character.role == KILLER_ROLE:
                    is_win = True
                    break
                else:
                    print_incorrect_guess()
                    num_guesses_left -= 1
                    if num_guesses_left > 0:
                        print_guesses_remaining(num_guesses_left)

                if num_guesses_left == 0:
                    is_lose = True
                    break

            else:
                console.print("[red]Invalid input. Please enter a valid suspect number.[/red]")

        except ValueError:
            console.print("[red]Invalid input. Please enter a number.[/red]")

    # 打印最终的结果
    print_result(is_win, is_lose, killer_character.name)

    is_end = is_win or is_lose
    return {"result": "end", "num_guesses_left": num_guesses_left} if is_end else {"result": "sherlock", "num_guesses_left": num_guesses_left}

# 节点：添加对话子图，即对话循环
def conversation(state: GenerateGameState):
    """
    游戏循环图的一部分。

    管理夏洛克/玩家与角色之间的主要对话循环。

    参数：
        state (GenerateGameState): 包含以下内容的LangGraph状态对象：
            - selected_character_id: 要对话的角色ID
            - characters: 所有角色对象的列表
            - story_details: 完整的故事信息

    返回：
        dict: 包含以下内容：
            - messages: 如果选择了角色，则包含对话消息的列表
            - END常量：如果没有选择角色（将进入猜测阶段）

    注意：
        - 实现递归限制以防止无限循环
        - 处理对话流程和状态管理
        - 与对话子图集成
    """
    selected_character_id = state['selected_character_id']
    if selected_character_id is not None:
        characters = state['characters']
        character = characters[selected_character_id]
        inputs = {
            "character": character,
            "story_details": state['story_details'],
        }
        response = conversation_graph.invoke(inputs,{"recursion_limit": 50})

        return {"messages": [response['messages']]}
    else:
        return END

# 对话子图的构建
# 创建对话图谱以充当对话循环
conversation_builder = StateGraph(ConversationState)

conversation_builder.add_node("character_introduction", character_introduction)
conversation_builder.add_node("ask_question", ask_question)
conversation_builder.add_node("answer_question", answer_question)

conversation_builder.add_edge(START, "character_introduction")
conversation_builder.add_edge("character_introduction", "ask_question")
conversation_builder.add_conditional_edges("ask_question", where_to_go, {"continue": "answer_question", "end": END})
conversation_builder.add_edge("answer_question", "ask_question")

conversation_graph = conversation_builder.compile()

# 创建核心游戏图
builder = StateGraph(GenerateGameState)

builder.add_node("create_characters", create_characters)
builder.add_node("create_story", create_story)
builder.add_node("narrator", narrartor)
builder.add_node("sherlock", sherlock)
builder.add_node("guesser", guesser)
builder.add_node("conversation", conversation)

builder.add_edge(START, "create_characters")
builder.add_edge("create_characters", "create_story")
builder.add_edge("create_story", "narrator")
builder.add_edge("narrator", "sherlock")

builder.add_conditional_edges("sherlock",
                              lambda state: "next_talk" if state.get('selected_character_id') is not None else "end_talks",
                              {
                                  "next_talk": "conversation",
                                  "end_talks": "guesser"
                              })

builder.add_edge("conversation", "sherlock")
builder.add_conditional_edges("guesser",
                              lambda state: state.get("result"),
                              {"sherlock": "sherlock", "end": END})

# 编译
graph = builder.compile()

max_characters = 5
num_guesses_left: int = 3
environment = "Mistral office in Paris"

output = graph.invoke({"environment":environment,"max_characters":max_characters, "num_guesses_left": num_guesses_left})

