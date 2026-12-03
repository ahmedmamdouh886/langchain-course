from typing import Literal, TypedDict

from dotenv import load_dotenv

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt # We will use Command object to resume the graph. interrupt: This is what stops our graph and waits for a human.


load_dotenv()




class State(TypedDict):
    # The input from the user.
    input: str

    # The user feedback which is gonna be collected during the execution of the graph.
    user_feedback: str





def step_1(state: State) -> None:
    print("--- Step 1 ---")


def human_feedback(state: State) -> Command[Literal["step_3", "__end__"]]:
    print("--- Human feedback 1 ---")

    # When the graph reaches interrupt, it stops right here, saves its state with the checkpointer, and hands this message back to whoever is running the graph.
    # Later, when we resume the graph with a Command, the value we send becomes the return value of interrupt.
    # So, feedback holds what the human answered, and we put it in the state as user feedback.
    # One thing to remember, when we resume, this node runs again from the start, so keep the code before interrupt function safe to run twice.
    feedback = interrupt("Please provide feedback:")

    # If the human types approve, we return a command that updates the user feedback and goes to step three.
    if feedback == "approve":
        return Command(update = {"user_feedback": feedback}, goto = "step_3")

    # Otherwise, we return a command that goes to the end. Since the node now chooses where to go,
    return Command(update = {"user_feedback": feedback}, goto = END)


def step_3(state: State) -> None:
    print("--- Step 3 ---")


builder = StateGraph(State)
builder.add_node("step_1", step_1)
builder.add_node("human_feedback", human_feedback)
builder.add_node("step_3", step_3)
builder.add_edge(START, "step_1")
builder.add_edge("step_1", "human_feedback")
# we remove the edge from human feedback to step three. If we kept it, step three would still
# run after a reject. (Check if feedback == "approve": in the human_feedback node).
# builder.add_edge("human_feedback", "step_3")
builder.add_edge("step_3", END)

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

graph.get_graph().draw_mermaid_png(output_file_path="graph.png")


if __name__ == "__main__":
    thread = {"configurable": {"thread_id": "1"}}

    initial_input = {"input": "Hello world"}

    # so we'll use graph.stream, which receives the initial input and the thread, and we'll give
    # it the stream mode of values. So for every event over here, we want to print it. Let's now run it.
    # For debugging.
    for event in graph.stream(initial_input, thread, stream_mode = "values"):
        print(event)

    # This gives us a snapshot of the state for that thread.
    state = graph.get_state(thread)

    print(state.next)  # The next node that should run in our graph according to the given thread, which is the node from where we stopped.
    print(state.values) # The current state.

    # Here in the prompt to the user we show the question that the node asked.
    user_input = input(state.interrupts[0].value)

    # Command(resume = user_input) this will continue the execution
    # exactly from where we stopped (This line user_input = input(state.interrupt[0].value)), and the human feedback node will get the user input as the
    # return value of interrupt. 
    # For debugging.
    for event in graph.stream(Command(resume = user_input), thread, stream_mode = "values"):
        print(event)


    # This gives us all the checkpoints the memory saver stored for this thread, one snapshot per step, the newest first.
    # For debugging.
    print("-- State history --")
    for snapshot in graph.get_state_history(thread):
        print(snapshot.next, snapshot.values)

