// @ts-check

/** @typedef {"home"|"stop"|"resume"|"charge"} OrderAction */
/** @typedef {"why"|"doing"|"where"|"charge"} Question */
/** @typedef {{who:string|null}} Addressed */
/** @typedef {Addressed&{kind:"parcel",colour:string|null}} ParcelRequest */
/** @typedef {Addressed&{kind:"deliver"}} DeliverRequest */
/** @typedef {Addressed&{kind:"order",action:OrderAction}} OrderRequest */
/** @typedef {Addressed&{kind:"ask",about:Question}} AskRequest */
/** @typedef {Addressed&{kind:"negated"}} NegatedRequest */
/** @typedef {ParcelRequest|DeliverRequest|OrderRequest|AskRequest|NegatedRequest} PlainRequest */

export const EVERYONE="all";
const NUMBERS=Object.freeze(["one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve"]);
const PREFIXES=Object.freeze(new Map([["d","D"],["drone","D"],["r","R"],["rover","R"],["w","W"],["walker","W"],["courier","W"],["walker courier","W"]]));
const VEHICLE="(?:drone|rover|walker courier|walker|courier) ?(?:number )?(?:\\d+|"+NUMBERS.join("|")+")|[drw]\\d+";
const FLEET="all (?:of )?(?:the |my )?(?:drones|vehicles)|all drones|all of you|every drone|everyone|everybody|the fleet|fleet";
const COLOUR="red|blue|green|yellow|purple|orange";
const PARCEL="(?:the |a |an |that |this |your |my )?(?:nearest |closest |next |waiting )?(?:(?<colour>"+COLOUR+") )?(?:parcel|package|packet|box|carton)";
const COLOURED="(?:the |a |that )?(?<colour>"+COLOUR+") one";
const LOAD="(?:it|that|this|(?:the|your|that|this) (?:parcel|package|packet|box|carton|delivery|order))";
const DROP="(?:the |its |your )?(?:drop ?off(?: point)?|drop(?: point)?|destination|customer|address)";
const REACH="(?:(?:head|go|fly|drive|walk|roll|move|travel|navigate|proceed|get|make your way)(?: on)?(?: over| straight| back)? )?to";
const FETCH="(?:go (?:and )?)?(?:get|fetch|collect|grab|find|pick up)|go for";

/** @param {string} source */
const whole=source=>new RegExp("^(?:"+source+")$");
const LEADING=/^(?:please|hey|hi|hello|ok|okay|alright|right|now|just|so|and|then|(?:can|could|would|will) you|i(?: would|d)? (?:want|need|like) you to|you can|kindly) /;
const TRAILING=/ (?:please|now|right now|for me|thanks|thank you|then|immediately)$/;
const CALLED=new RegExp("^(?:(?:send|tell|ask|get|have) )?(?<name>"+VEHICLE+"|"+FLEET+")(?: (?<rest>.+))?$");
const CALLED_LAST=new RegExp("^(?<rest>.+) (?<name>"+VEHICLE+")$");
const NAMED=new RegExp("\\b(?<name>"+VEHICLE+")\\b");
const NEGATED=/^(?:no )?(?:dont|do not|never|not|you (?:shouldnt|should not|mustnt|must not))(?: |$)/;

const PARCEL_WORDS=[whole("(?:"+REACH+"|"+FETCH+") "+PARCEL),whole("(?:"+REACH+"|"+FETCH+") "+COLOURED),whole("(?:go )?(?:and )?pick "+PARCEL+" up")];
const DELIVER_WORDS=[whole("(?:take|bring|carry|fly|drive|get) "+LOAD+"(?: over)? to "+DROP),whole("deliver(?: "+LOAD+")?"),whole("drop "+LOAD+" off|drop off "+LOAD),whole("make (?:the|your) delivery")];
/** @type {ReadonlyArray<readonly [OrderAction,RegExp]>} */
const ORDER_WORDS=[
  ["home",whole("(?:come|head|fly|go|get|return|turn)(?: on)?(?: straight)?(?: back)?(?: to)?(?: the)? (?:home|base|start)|(?:come|head|fly|go|turn) back|return|home")],
  ["stop",whole("(?:hold|hang) on|hold up|hold it|hold (?:your )?position|(?:stop|wait|hold|hover|pause|halt|freeze)(?: there| here| right there| right here| moving| flying| a (?:moment|second|minute|sec))?|stay (?:there|here|put|where you are)|stand by")],
  ["resume",whole("carry on|keep going|continue|go on|resume|proceed|go ahead|(?:get |go )?back to work|(?:carry on|continue) with (?:your|the) (?:job|work|delivery|survey|order)")],
  ["charge",whole("(?:go |go and |go to )?(?:re)?charge(?: up| yourself| your battery)?|go and get charged|(?:"+REACH+") (?:the |a |your )?(?:nearest )?(?:charger|charging station)|charge")]
];
const ABOUT_YOU="(?:you|"+VEHICLE+")";
/** @type {ReadonlyArray<readonly [Question,RegExp]>} */
const QUESTIONS=[
  ["why",whole("(?:why|how come)(?: (?:did|are|were|have|do|is|was|has|does) "+ABOUT_YOU+"(?: .+)?| "+ABOUT_YOU+" .+| (?:that|there|this)(?: .+)?)?|what made "+ABOUT_YOU+" .+|(?:what is|whats) your reason(?: .+)?|explain (?:yourself|your (?:decision|choice)|that)")],
  ["doing",whole("(?:what (?:are|is)|whats) "+ABOUT_YOU+" (?:doing|up to)(?: .+)?|(?:what is|whats) your status")],
  ["where",whole("where (?:are|is) "+ABOUT_YOU+"(?: (?:going|headed|heading|flying|driving|walking|off)(?: to)?)?|where to|(?:what is|whats) your destination")],
  ["charge",whole("how (?:much (?:charge|battery|power) (?:do you have|have you got|is)|charged are you|is your battery)(?: left)?|(?:what is|whats) your (?:battery|charge)(?: level)?")]
];

/** @param {string} raw */
const spokenWords=raw=>raw.toLowerCase().replace(/['’`]/g,"").replace(/[^\p{L}\p{N}.\s-]+/gu," ").replace(/\.(?!\d)/g," ").replace(/(\p{L})-(?=\p{L})/gu,"$1 ").replace(/\s+/g," ").trim();

/** @param {string} text */
function withoutFiller(text){
  let kept=text;
  for(;;){
    const shorter=kept.replace(LEADING,"").replace(TRAILING,"");
    if(shorter===kept)return kept;
    kept=shorter;
  }
}

/** @param {string} name */
function idOf(name){
  const [,kind,number]=name.match(/^([a-z ]*?) ?(?:number )?(\d+|[a-z]+)$/)??[];
  const prefix=PREFIXES.get(kind??"");
  if(!prefix||!number)return EVERYONE;
  return prefix+(/^\d+$/.test(number)?Number(number):NUMBERS.indexOf(number)+1);
}

const VERB=/^to (?=(?:go|fly|head|come|get|fetch|collect|grab|find|pick|take|bring|deliver|stop|hold|wait|carry|keep|continue|charge|recharge|return|move|travel|drive|walk)\b)/;

/** @param {string} text @returns {{who:string|null,rest:string}} */
function addressedIn(text){
  const found=text.match(CALLED)?.groups;
  if(found?.name&&found.rest)return {who:idOf(found.name),rest:withoutFiller(found.rest.replace(VERB,""))};
  const last=text.match(CALLED_LAST)?.groups;
  if(last?.name&&last.rest&&bodyOf(withoutFiller(last.rest)))return {who:idOf(last.name),rest:withoutFiller(last.rest)};
  return {who:null,rest:text};
}

/** @typedef {{kind:"parcel",colour:string|null}|{kind:"deliver"}|{kind:"order",action:OrderAction}|{kind:"ask",about:Question}|{kind:"negated"}} Body */

/** @param {string} text @returns {Body|null} */
function bodyOf(text){
  if(NEGATED.test(text))return {kind:"negated"};
  const question=QUESTIONS.find(([,pattern])=>pattern.test(text));
  if(question)return {kind:"ask",about:question[0]};
  for(const pattern of PARCEL_WORDS){
    const found=text.match(pattern);
    if(found)return {kind:"parcel",colour:found.groups?.colour??null};
  }
  if(DELIVER_WORDS.some(pattern=>pattern.test(text)))return {kind:"deliver"};
  const order=ORDER_WORDS.find(([,pattern])=>pattern.test(text));
  return order?{kind:"order",action:order[0]}:null;
}

/** @param {string} raw @returns {PlainRequest|null} */
export function plainCommand(raw){
  const text=withoutFiller(spokenWords(raw)),{who,rest}=addressedIn(text),body=bodyOf(rest);
  if(!body)return null;
  if(who!==null||body.kind!=="ask")return {who,...body};
  const named=rest.match(NAMED)?.groups?.name;
  return {who:named?idOf(named):null,...body};
}

/** @param {PlainRequest} request */
export const movesNothing=request=>request.kind==="ask"||request.kind==="negated";

/** @param {string} raw @returns {string|null} */
export function withoutPoliteness(raw){
  const said=spokenWords(raw),{who,rest}=addressedIn(withoutFiller(said));
  const shorter=who===null?rest:who===EVERYONE?"all drones "+rest:who+" "+rest;
  return shorter.toLowerCase()===said?null:shorter;
}

/** @typedef {{request:PlainRequest,again:null}|{request:null,again:string}} Reading */

/** @param {string} raw @param {(text:string)=>boolean} isPlace @returns {PlainRequest|null} */
export function answeredFirst(raw,isPlace){
  const request=plainCommand(raw);
  return request&&movesNothing(request)&&!isPlace(raw)?request:null;
}

/** @param {string} raw @param {(text:string)=>boolean} known @param {(text:string)=>boolean} addressed @returns {Reading|null} */
export function readAfter(raw,known,addressed){
  if(known(raw))return null;
  const request=plainCommand(raw);
  if(request)return {request,again:null};
  const again=withoutPoliteness(raw);
  return again===null||addressed(raw)&&!addressed(again)?null:{request:null,again};
}
