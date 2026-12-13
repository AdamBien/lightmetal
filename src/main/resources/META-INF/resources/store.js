import { configureStore } from "@reduxjs/toolkit";
import { consoleReducer } from "./console/entity/ConsoleReducer.js";

const store = configureStore({ reducer: { console: consoleReducer } });
export default store;
