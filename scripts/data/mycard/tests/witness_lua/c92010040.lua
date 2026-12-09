-- ADR 0013 witness fixture: condition raises a Lua error while armed. The public bit must be
-- false and the native message handler must have seen type 1 (a separate diagnostic status).
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	e:SetCondition(s.cond)
	c:RegisterEffect(e)
end
function s.cond(e)
	if PW_ARMED then error("pw_error") end
	return false
end
