import test from "node:test";
import assert from "node:assert/strict";
import {placeGoesFirst} from "../../scripts/flight.js";

test("a place given ahead of its holder stays given: the drone it was given to is not overtaken by the one it overtook, even when that one could now be done and gone first",()=>{
  assert.equal(placeGoesFirst(6,[{seconds:9,given:false}]),true,"a holder 9 s away yields to a drone done and gone in 6 s");
  assert.equal(placeGoesFirst(6,[{seconds:9,given:true}]),false,"a holder that was given the place ahead yields it back");
  assert.equal(placeGoesFirst(6,[{seconds:5,given:false}]),false,"a holder 5 s away yields to a drone that needs 6 s");
  assert.equal(placeGoesFirst(6,[{seconds:9,given:false},{seconds:4,given:false}]),false,"a place two hold is given while one of them arrives first");
  assert.equal(placeGoesFirst(6,[]),false,"a place nobody holds is given ahead");
});
