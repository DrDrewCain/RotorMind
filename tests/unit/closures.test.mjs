import test from "node:test";
import assert from "node:assert/strict";
import {parseCsv,keptRows,streetKey,fieldValues,streetIndex,onStreet,numberedPlaces,placeOfNumber,sideOf,gridPoint,placeRow,pavementsAlong,closureDays,routeMeets,closedPieces,routeNear,standingOn,unknownOn} from "../../scripts/closures.js";

const header="uniquekey,applicationstatus,currentmilestone,applicationstartdate,applicationenddate,applicationprocesseddate,applicationissueddate,comments,streetnumberfrom,streetnumberto,direction,streetname,suffix,streetclosure,latitude,longitude";
const row=(key,{status="Open",milestone="Inspection",start="2025-03-01T00:00:00.000",end="2025-03-04T23:59:59.000",processed="2025-02-20T10:00:00.000",issued="2025-02-21T10:00:00.000",comments="",closure="Sidewalk"}={})=>
  [key,status,milestone,start,end,processed,issued,comments,"100","120","N","STATE","ST",closure,"41.88","-87.62"].join(",");

test("the reader keeps commas, doubled quotes and line breaks inside quoted fields",()=>{
  const text=header+"\n"+row("1",{comments:"\"crane, 2 days\nthen \"\"open\"\"\""})+"\r\n"+row("2")+"\n";
  const rows=parseCsv(text);
  assert.equal(rows.length,2);
  assert.equal(rows[0].comments,"crane, 2 days\nthen \"open\"");
  assert.equal(rows[1].uniquekey,"2");
  assert.equal(rows[1].streetclosure,"Sidewalk");
});

test("rows are kept only when issued, dated, in order, live and starting in 2015 to 2026, and every group left out is counted",()=>{
  const text=[header,
    row("kept"),
    row("cancelled",{status:"Cancelled"}),
    row("withdrawn",{milestone:"Application Withdrawn"}),
    row("denied",{status:"Denied"}),
    row("nostart",{start:""}),
    row("noend",{end:""}),
    row("backwards",{start:"2025-03-05T00:00:00.000",end:"2025-03-01T00:00:00.000"}),
    row("early",{start:"2014-12-31T00:00:00.000",end:"2015-01-02T00:00:00.000"}),
    row("late",{start:"2027-01-01T00:00:00.000",end:"2027-01-02T00:00:00.000"}),
    row("unissued",{issued:""})].join("\n");
  const {kept,left}=keptRows(parseCsv(text));
  assert.deepEqual(kept.map(r=>r.uniquekey),["kept"]);
  assert.deepEqual(left,{notIssued:1,cancelled:3,noDates:2,endBeforeStart:1,outsideYears:2});
});

test("the values of status and milestone are listed with their counts before anything is placed",()=>{
  const rows=parseCsv([header,row("a"),row("b",{status:"Closed"}),row("c")].join("\n"));
  assert.deepEqual(fieldValues(rows,"applicationstatus"),[["Open",2],["Closed",1]]);
});

test("street names are matched with abbreviations spelled out and case ignored",()=>{
  assert.equal(streetKey("N","STATE","ST"),"north state street");
  assert.equal(streetKey("E","Lower Wacker","DR"),"east lower wacker drive");
  assert.equal(streetKey("","Michigan","AVE"),"michigan avenue");
  assert.equal(streetKey("W","Jackson","BLVD"),"west jackson boulevard");
  assert.equal(streetKey(null,"North State Street",null),"north state street");
  assert.equal(streetKey(null,"East Ida B. Wells Drive",null),streetKey("E","IDA B WELLS","DR"),"full stops in a name are dropped");
});

const streets=streetIndex([
  {name:"North State Street",kind:"road",points:[[0,-100],[0,-50],[0.2,0]]},
  {name:"South State Street",kind:"road",points:[[0.2,0],[0,100]]},
  {name:"West Madison Street",kind:"road",points:[[-100,0],[0,0]]},
  {name:null,kind:"path",points:[[5,-100],[5,100]]}
]);

test("streets are indexed by their spelled-out name, with a direction along them and whether they run north and south",()=>{
  assert.deepEqual([...streets.keys()].sort(),["north state street","south state street","west madison street"]);
  assert.equal(streets.get("north state street").northSouth,true);
  assert.equal(streets.get("west madison street").northSouth,false);
});

test("a point is projected onto its street, with its place along it, its distance and the side it lies on",()=>{
  const state=streets.get("north state street");
  const west=onStreet(state,-3,-60),east=onStreet(state,4,-20);
  assert.ok(Math.abs(west.distance-3)<1e-9&&west.side==="even","west of a north-south street is the even side");
  assert.equal(east.side,"odd");
  assert.ok(Math.abs(Math.abs(west.place-east.place)-40)<0.1);
  const madison=onStreet(streets.get("west madison street"),-40,-2);
  assert.equal(madison.side,"even","north of an east-west street is the even side");
  assert.equal(onStreet(streets.get("west madison street"),-40,2).side,"odd");
});

test("each number takes the median place of the rows that start there, and an end number is placed between its nearest numbered neighbours",()=>{
  const pairs=numberedPlaces([{key:"k",number:100,place:10},{key:"k",number:100,place:12},{key:"k",number:100,place:50},{key:"k",number:140,place:30},{key:"j",number:1,place:0}]).get("k");
  assert.deepEqual(pairs,[[100,12],[140,30]]);
  assert.equal(placeOfNumber(pairs,120),21);
  assert.equal(placeOfNumber(pairs,140),30);
  assert.equal(placeOfNumber(pairs,150),null,"no numbered place beyond it, so the grid decides");
  assert.equal(placeOfNumber([[100,12],[400,30]],250),null,"no numbered place within 100 numbers");
  assert.equal(placeOfNumber([[100,12],[400,30]],180),12+18*80/300);
});

test("ranges of one parity close one side, mixed ranges close both",()=>{
  assert.equal(sideOf(100,120),"even");
  assert.equal(sideOf(101,101),"odd");
  assert.equal(sideOf(100,111),"both");
});

test("the city grid puts 800 numbers in a mile, 1,200 on north-south streets between Madison and Roosevelt",()=>{
  const zero={x:10,z:20},perMile=1609.344;
  assert.deepEqual(gridPoint({northSouth:true,direction:"N",number:800,zero,unitsPerMetre:1}),{x:10,z:20-perMile});
  assert.deepEqual(gridPoint({northSouth:true,direction:"S",number:600,zero,unitsPerMetre:1}),{x:10,z:20+perMile/2});
  assert.deepEqual(gridPoint({northSouth:true,direction:"S",number:1600,zero,unitsPerMetre:1}),{x:10,z:20+perMile*1.5});
  assert.deepEqual(gridPoint({northSouth:false,direction:"W",number:400,zero,unitsPerMetre:.25}),{x:10-perMile/2*.25,z:20});
  assert.deepEqual(gridPoint({northSouth:false,direction:"E",number:200,zero,unitsPerMetre:1}),{x:10+perMile/4,z:20});
});

const at=z=>onStreet(streets.get("north state street"),0,z).place;
const world={streets,pairsOf:key=>key==="north state street"?[[100,at(-20)],[200,at(-60)]]:[],toWorld:(lat,lon)=>[lon,lat],unitsPerMetre:1,zero:{x:0,z:0}};
const closure=(over={})=>({direction:"N",streetname:"STATE",suffix:"ST",streetnumberfrom:"100",streetnumberto:"150",latitude:"-20",longitude:"-2",...over});

test("a row is placed from its own point to its end number on the side its parity names, or fails with its reason",()=>{
  const placed=placeRow(closure(),world);
  assert.equal(placed.key,"north state street");
  assert.equal(placed.side,"even");
  assert.ok(Math.abs(Math.abs(placed.to-placed.from)-20)<0.1&&!placed.grid);
  assert.equal(placeRow(closure({streetnumberto:"100"}),world).to,placeRow(closure({streetnumberto:"100"}),world).from,"a single number closes a point");
  assert.equal(placeRow(closure({streetname:"NOWHERE"}),world).failed,"noStreet");
  assert.equal(placeRow(closure({longitude:"-40"}),world).failed,"farFromStreet");
  assert.equal(placeRow(closure({streetnumberfrom:""}),world).failed,"noNumbers");
  assert.equal(placeRow(closure({streetnumberto:"400"}),world).grid,true,"no numbered place near the end number: the city grid, flagged");
});

const netEdges=[
  {kind:"road",name:"North State Street",points:[[0,-100],[0,0]],lanes:[[[[1,-100],[1,0]]],[[[-1,0],[-1,-100]]]],valid:[true,true]},
  {kind:"path",name:null,points:[[-4,-90],[-4,-10]],lanes:[[[[-4,-90],[-4,-10]]],[[[-4,-10],[-4,-90]]]],valid:[true,true]},
  {kind:"path",name:null,points:[[-30,-90],[-30,-10]],lanes:[[[[-30,-90],[-30,-10]]],[[[-30,-10],[-30,-90]]]],valid:[true,true]}
];

test("a closed side takes the rover lane on that side and the footways along it within 15 m, and nothing on the far side",()=>{
  const state=streets.get("north state street");
  const west=pavementsAlong(netEdges,state,"even",at(-60),at(-20),{reach:15});
  assert.deepEqual(west.map(p=>[p.edge,p.dir]).sort(),[[0,1],[1,0],[1,1]]);
  const east=pavementsAlong(netEdges,state,"odd",at(-60),at(-20),{reach:15});
  assert.deepEqual(east.map(p=>[p.edge,p.dir]),[[0,0]]);
  assert.equal(pavementsAlong(netEdges,state,"both",at(-50),at(-50),{reach:15}).length,4,"a point closes what passes it");
});

test("each day counts the closures standing and those the morning records do not hold, and the upper-end day is the earliest with the most unknown",()=>{
  const dated=(start,end,processed)=>({row:{applicationstartdate:start+"T00:00:00.000",applicationenddate:end+"T23:59:59.000",applicationprocesseddate:processed+"T09:00:00.000"}});
  const days=closureDays([dated("2025-01-02","2025-01-04","2025-01-03"),dated("2025-01-03","2025-01-03","2025-01-05"),dated("2024-12-30","2025-01-02","2024-12-01")],"2025");
  const of=day=>days.all.find(d=>d.day===day);
  assert.deepEqual(of("2025-01-02"),{day:"2025-01-02",standing:2,unknown:1,unknownNextMorning:1});
  assert.deepEqual(of("2025-01-03"),{day:"2025-01-03",standing:2,unknown:1,unknownNextMorning:2},"a row processed that day is known that morning, and unknown if it counts only from the next");
  assert.equal(days.all.length,365);
  assert.equal(days.worst.day,"2025-01-02");
});

const stretch={side:"even",from:at(-60),to:at(-20),pavements:[[0,1],[1,0],[1,1]]};
const meets=steps=>routeMeets(netEdges,steps,stretch,{street:streets.get("north state street"),half:.4});

test("a route meets a closure only where it drives the closed side's lane inside the stretch, widened by the rover's half-width",()=>{
  assert.equal(meets([{edge:0,dir:1,a:70,b:50}]),true,"the closed lane, inside the stretch");
  assert.equal(meets([{edge:0,dir:0,a:50,b:70}]),false,"the far side of the same street");
  assert.equal(meets([{edge:0,dir:1,a:95,b:85}]),false,"the closed lane, beyond the stretch");
  assert.equal(meets([{edge:0,dir:1,a:100,b:80.3}]),true,"the body reaches 0.3 m past its centre into the stretch");
  assert.equal(meets([{edge:0,dir:1,a:100,b:80.5}]),false,"0.5 m short of the stretch, the body does not reach it");
  assert.equal(meets([{edge:2,dir:0,a:10,b:70},{edge:1,dir:0,a:30,b:40}]),true,"a footway along the closed side");
  assert.equal(meets([{edge:2,dir:0,a:10,b:70}]),false,"a footway 30 m away");
});

test("a point closure blocks a route whose driven part passes the point, and nothing short of it",()=>{
  const point={...stretch,from:at(-50),to:at(-50)};
  const street=streets.get("north state street");
  assert.equal(routeMeets(netEdges,[{edge:0,dir:1,a:60,b:40}],point,{street,half:.4}),true);
  assert.equal(routeMeets(netEdges,[{edge:0,dir:1,a:60,b:51}],point,{street,half:.4}),false);
});

test("within 15 m counts a route that passes a closed pavement inside the stretch on either side, and not one farther off",()=>{
  const street=streets.get("north state street"),pieces=closedPieces(netEdges,stretch,street,{spacing:.25});
  const line=(x,z0,z1)=>[[x,z0],[x,z1]];
  assert.equal(routeNear(line(1,-50,-30),pieces,15),true,"the far side");
  assert.equal(routeNear(line(-15,-50,-30),pieces,15),true,"11 m from the closed footway");
  assert.equal(routeNear(line(-30,-50,-30),pieces,15),false,"26 m away");
  assert.equal(routeNear(line(1,-5,-1),pieces,15),false,"same side of the street, 15 m beyond the stretch's end");
});

test("the closures unknown on a morning are those standing that day and processed after it",()=>{
  const dated=(start,end,processed)=>({row:{applicationstartdate:start+"T00:00:00.000",applicationenddate:end+"T23:59:59.000",applicationprocesseddate:processed+"T09:00:00.000"}});
  const rows=[dated("2025-07-20","2025-07-25","2025-07-23"),dated("2025-07-20","2025-07-25","2025-07-22"),dated("2025-07-20","2025-07-21","2025-07-23"),dated("2025-07-22","2025-07-22","2025-07-01")];
  assert.deepEqual(standingOn(rows,"2025-07-22"),[rows[0],rows[1],rows[3]]);
  assert.deepEqual(unknownOn(rows,"2025-07-22"),[rows[0]],"processed that very day counts as known under the reading kinder to the planner, unknown under the other; both readings agree only on the first");
});
