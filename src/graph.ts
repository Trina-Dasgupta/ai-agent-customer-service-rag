import readline from "node:readline/promises";
import { MemorySaver, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { StateAnnotation } from "./state";
import { model } from "./model";
import { getOffers, knowlegeBaseRetreiverTool } from "./tools";
import type { AIMessage } from "@langchain/core/messages";

// marketing tools 
const marketingTools=[getOffers];
const marketingToolNode=new ToolNode(marketingTools); 

// learning tools
const learningTools=[knowlegeBaseRetreiverTool];
const learningToolNode=new ToolNode(learningTools);

async function frontDeskSupport(state:typeof StateAnnotation.State) {
    const SYSTEM_PROMPT=`You are frontline support staff for Marketing Goals, an ed-tech company that helps software developers excel in their careers through practical web development and Generative AI courses.
    Be concise in you responses.
    You can chat with students and help them with basix questions,but if the student is having a marketing or learning support query,do not try to answer the question directly or gather information.
    Instead,immediately transfer them to the marketing team(promo codes,discounts,offers, and special campaigns) or learning support team(courses,syllabus coverage,learning paths, and study strategies) by asking the user to hold for a moment.
    Otherwise just respond conversationally.`

    const supportResponse=await model.invoke([
        {
            role:'system',
            content:SYSTEM_PROMPT
        },
        ...state.messages
    ]);

    const CATEGORIZED_SYSTEM_PROMPT=`You are an expert customer support routing system.Your job is to detect whether a customer support representative is routing a user to a marketing team or a learning support team,,or if they are just responding conversationally.`

    const CATEGORIZATION_HUMAN_PROMPT=`The previous conversation is an interaction between a customer support representative and a user.Extract whether the representative is routing the user to a marketing team or a learning support team,or whether they are just responding conversationally.
    Respond with a JSON object containing a single key called "nextRepresentative" with one of the following values:
    If they want to route the user to the marketing team,respond with "MARKETING".
    If they want to route the user to the learning support team,respond with "LEARNING".
    Otherwise,respond only with the work "RESPOND.`

    const categorizationResponse=await model.invoke([
        {
            role:'system',
            content:CATEGORIZED_SYSTEM_PROMPT
        },
        ...state.messages,
        supportResponse,
        {
            role:'user',
            content:CATEGORIZATION_HUMAN_PROMPT
        },
        
    ],{
        'response_format':{
            type:'json_object'
        }
    });
    const categorizationOutput=JSON.parse(categorizationResponse.content as string);
    return {
        messages:[supportResponse],
        nextRepresentative:categorizationOutput.nextRepresentative
    };
}

async function marketingSupport(state:typeof StateAnnotation.State) {
    const llmWithTools=model.bindTools(marketingTools);
    
    const SYSTEM_PROMPT=`You are part of the Marketing Team at Marketing Goals, an ed-tech company that helps software developers excel in their careers through practical web development and Generative AI courses.
    You specializes in handling questions about promo codes,discounts,offers, and special campaigns.
    Answer clearly,concisely and in a friendly manner.For queries outside promotions(course content,learning), politely redirect the student to the correct team.
    Important: Answer only using given context,else say I don't have enough information about it.`

    let trimmedHistory=state.messages;
    if(trimmedHistory.at(-1)?.getType()=='ai'){
        trimmedHistory=trimmedHistory.slice(0,-1);
    }

    const marketingResponse=await llmWithTools.invoke([
        {
            role:'system',
            content:SYSTEM_PROMPT
        },
        ...trimmedHistory,
    ]);
    
    return {
        messages:[marketingResponse]
    };
}

async function learningSupport(state:typeof StateAnnotation.State) {
    const SYSTEM_PROMPT=`You are part of the Learning Support  Team at Marketing Goals, an ed-tech company that helps software developers excel in their careers through practical web development and Generative AI courses.
    You assist students with questions about available courses,syllabus coverage,learning paths, and study strategies.Keep your answer concise,clear, and supportive.Strictly use information from retreived context for answering queries.If the query is about learning issues,politely redirect the student to the respective team.
    Important: Call retrieve_learning_knowledge_base max 3 times if the tool result is not relavant to original query.`

    let trimmedHistory=state.messages;
    if(trimmedHistory.at(-1)?.getType()=='ai'){
        trimmedHistory=trimmedHistory.slice(0,-1);
    }

    const llmWithTools=model.bindTools(learningTools);

    const learningResponse=await llmWithTools.invoke([
        {
            role:'system',
            content:SYSTEM_PROMPT
        },
        ...trimmedHistory,
    ]);
    
    return {
        messages:[learningResponse]
    };

}

 function whoIsNext(state:typeof StateAnnotation.State) {
    if(state.nextRepresentative.includes('MARKETING')){
        return 'marketingSupport';
    }else if(state.nextRepresentative.includes('LEARNING')){
        return 'learningSupport';
    }else if(state.nextRepresentative.includes('RESPOND')){
        return '__end__';
    }else{
        return '__end__';
    }

}

function isMarketingTools(state:typeof StateAnnotation.State) {
    const lastMessages=state.messages[state.messages.length-1] as AIMessage;
    if(lastMessages.tool_calls?.length){
        return 'marketingTools';
    }
    return '__end__';
}

function isLearningTools(state:typeof StateAnnotation.State) {
    const lastMessages=state.messages[state.messages.length-1] as AIMessage;
    if(lastMessages.tool_calls?.length){
        return 'learningTools';
    }
    return '__end__';
}

const graph=new StateGraph(StateAnnotation).addNode('frontDeskSupport',frontDeskSupport).addNode('marketingSupport',marketingSupport).addNode('learningSupport',learningSupport)
.addNode('marketingTools',marketingToolNode)
.addNode('learningTools',learningToolNode)
.addEdge('__start__','frontDeskSupport')
.addEdge('marketingTools','marketingSupport')
.addEdge('learningTools','learningSupport').
addConditionalEdges('frontDeskSupport',whoIsNext,{
    marketingSupport:'marketingSupport',
    learningSupport:'learningSupport',
    __end__:'__end__'
}).addConditionalEdges('marketingSupport',isMarketingTools,{
    marketingTools:'marketingTools',
    __end__:'__end__'
}).addConditionalEdges('learningSupport',isLearningTools,{
    learningTools:'learningTools',
    __end__:'__end__'
});

const app=graph.compile({checkpointer:new MemorySaver()});

async function main(){
    const rl=readline.createInterface(process.stdin,process.stdout);
    while(true){
        const query=await rl.question('You:');
        if(query=='exit'){
            break;
        }
        
        // Single invoke call with thread_id config
        const state=await app.invoke({
            messages:[
                {
                    role:'user',
                    content:query
                }
            ]
        },{
            configurable:{thread_id:'1'}
        });
        
        console.log("Assistant:",state?.messages[state?.messages?.length-1]?.content);
    }
    
    rl.close();
}
main();