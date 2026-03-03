import os, logging, asyncio
from collections import defaultdict
from telegram import Update, BotCommand
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import google.generativeai as genai

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GEMINI_API_KEY  = os.environ["GEMINI_API_KEY"]

genai.configure(api_key=GEMINI_API_KEY)

GENERATION_CONFIG = genai.types.GenerationConfig(
    temperature=0.85, top_p=0.95, top_k=40, max_output_tokens=2048,
)
SAFETY = [
    {"category": "HARM_CATEGORY_HARASSMENT",        "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH",       "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

MODES = {
    "normal":   ("Обычный",    "Умный быстрый ассистент.",      "Ты мощный AI-ассистент. Отвечай точно, умно и кратко. Общайся на языке пользователя."),
    "coder":    ("Кодер",      "Только код и техника.",          "Ты опытный разработчик. Пиши чистый рабочий код с комментариями. Объясняй кратко."),
    "tutor":    ("Репетитор",  "Объясняю пошагово с примерами.", "Ты лучший репетитор. Объясняй пошагово с примерами, простым языком."),
    "creative": ("Творческий", "Тексты, идеи, истории.",         "Ты творческий писатель. Пиши ярко, образно, нестандартно."),
}
ICONS = {"normal": "🧠", "coder": "💻", "tutor": "📚", "creative": "✍️"}
chat_sessions = defaultdict(list)
user_modes     = defaultdict(lambda: "normal")
MAX_HISTORY    = 20


async def send_long(update, text):
    for i in range(0, len(text), 4096):
        await update.message.reply_text(text[i:i+4096], parse_mode="Markdown")
        if i + 4096 < len(text):
            await asyncio.sleep(0.3)


async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    name = update.effective_user.first_name or "друг"
    await update.message.reply_text(
        f"👋 Привет, {name}!\n\n"
        "Я AI-ассистент на базе *Gemini 2.0 Flash* — быстрый и умный.\n\n"
        "📌 Команды:\n/clear — очистить историю\n/mode — сменить режим\n/help — справка\n\n"
        "Пиши что хочешь — отвечу! 🚀", parse_mode="Markdown"
    )


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 *Что я умею:*\n\n"
        "• Отвечать на любые вопросы\n• Писать и объяснять код\n"
        "• Решать задачи (математика, физика и т.д.)\n• Переводить тексты\n"
        "• Помогать с домашними заданиями\n• Генерировать идеи и тексты\n\n"
        "⚡ Помню контекст (последние 20 сообщений)\n"
        "🗑 /clear — начать с чистого листа\n🔧 /mode — сменить режим", parse_mode="Markdown"
    )


async def cmd_clear(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    chat_sessions[update.effective_user.id].clear()
    await update.message.reply_text("🗑 История очищена. Начинаем заново!")


async def cmd_mode(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    cur = user_modes[uid]
    lines = ["*Выбери режим:*\n"]
    for key, (name, desc, _) in MODES.items():
        mark = "✅ " if key == cur else "   "
        lines.append(f"{mark}{ICONS[key]} `/mode_{key}` — *{name}*\n_{desc}_")
    await update.message.reply_text("\n\n".join(lines), parse_mode="Markdown")


async def cmd_set_mode(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    uid  = update.effective_user.id
    key  = update.message.text.strip().replace("/mode_", "")
    if key in MODES:
        user_modes[uid] = key
        chat_sessions[uid].clear()
        name, _, _ = MODES[key]
        await update.message.reply_text(f"✅ Режим: *{ICONS[key]} {name}*\nИстория сброшена.", parse_mode="Markdown")
    else:
        await update.message.reply_text("❌ Неизвестный режим. Используй /mode")


async def handle_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    uid      = update.effective_user.id
    user_msg = update.message.text.strip()
    mode     = user_modes[uid]
    _, _, sys_prompt = MODES[mode]

    await ctx.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    history = chat_sessions[uid]
    history.append({"role": "user", "parts": [user_msg]})
    if len(history) > MAX_HISTORY:
        chat_sessions[uid] = history[-MAX_HISTORY:]

    try:
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            generation_config=GENERATION_CONFIG,
            safety_settings=SAFETY,
            system_instruction=sys_prompt,
        )
        chat = model.start_chat(history=chat_sessions[uid][:-1])
        response = await asyncio.to_thread(chat.send_message, user_msg)
        reply = response.text.strip()
        chat_sessions[uid].append({"role": "model", "parts": [reply]})
        await send_long(update, reply)

    except Exception as e:
        logger.error(f"Error uid={uid}: {e}")
        try:
            model = genai.GenerativeModel(
                model_name="gemini-2.0-flash",
                generation_config=GENERATION_CONFIG,
                system_instruction=sys_prompt,
            )
            response = await asyncio.to_thread(model.generate_content, user_msg)
            reply = response.text.strip()
            chat_sessions[uid] = [{"role": "model", "parts": [reply]}]
            await send_long(update, reply)
        except Exception as e2:
            logger.error(f"Fallback error: {e2}")
            await update.message.reply_text("⚠️ Ошибка AI. Попробуй снова через секунду.")


async def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    await app.bot.set_my_commands([
        BotCommand("start",        "Начать"),
        BotCommand("help",         "Справка"),
        BotCommand("clear",        "Очистить историю"),
        BotCommand("mode",         "Сменить режим"),
        BotCommand("mode_normal",  "Обычный режим"),
        BotCommand("mode_coder",   "Режим кодера"),
        BotCommand("mode_tutor",   "Режим репетитора"),
        BotCommand("mode_creative","Творческий режим"),
    ])
    for cmd in ["mode_normal", "mode_coder", "mode_tutor", "mode_creative"]:
        app.add_handler(CommandHandler(cmd, cmd_set_mode))
    app.add_handler(CommandHandler("start",   cmd_start))
    app.add_handler(CommandHandler("help",    cmd_help))
    app.add_handler(CommandHandler("clear",   cmd_clear))
    app.add_handler(CommandHandler("mode",    cmd_mode))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    logger.info("Bot started!")
    await app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    asyncio.run(main())
