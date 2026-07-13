from collections import defaultdict

# Stores conversations by session_id
conversation_memory = defaultdict(list)


def save_message(session_id, role, message):
    conversation_memory[session_id].append({
        "role": role,
        "message": message
    })


def get_history(session_id):

    return conversation_memory.get(session_id, [])


def clear_history(session_id):

    conversation_memory.pop(session_id, None)