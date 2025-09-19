import { StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { StateAnnotation } from "./state";
import { model } from "./model";
import { getOffers } from "./tools";
import type { AIMessage } from "@langchain/core/messages";


const marketingTools=[getOffers];
const marketingToolNode=new ToolNode(marketingTools);    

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
    console.log('marketing support');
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
    console.log('learning support');
    return state;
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

const graph=new StateGraph(StateAnnotation).addNode('frontDeskSupport',frontDeskSupport).addNode('marketingSupport',marketingSupport).addNode('learningSupport',learningSupport)
.addNode('marketingTools',marketingToolNode)
.addEdge('__start__','frontDeskSupport')
.addEdge('marketingTools','marketingSupport')
.addEdge('learningSupport','__end__').
addConditionalEdges('frontDeskSupport',whoIsNext,{
    marketingSupport:'marketingSupport',
    learningSupport:'learningSupport',
    __end__:'__end__'
}).addConditionalEdges('marketingSupport',isMarketingTools,{
    marketingTools:'marketingTools',
    __end__:'__end__'
});

const app=graph.compile();

async function main(){
    const stream=await app.stream({
        messages:[
            {
                role:'user',
                content:'Can I get promo in genai course?'
            }
        ]
    });
    for await(const chunk of stream){
        console.log("-----STEP----")
        console.log(chunk);
        console.log("-----STEP----")
    }
}
main();